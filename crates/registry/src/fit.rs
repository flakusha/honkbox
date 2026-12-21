//! Local, deterministic hardware-fit analysis for catalog entries.
//!
//! Pure std-only estimation: a machine profile (RAM, optional VRAM, CPU)
//! against model weight bytes and header metadata. Zero network, zero
//! external commands — the only file read is `/proc/meminfo` on Linux.
//! Undetectable quantities stay `None` / [`AcceleratorKind::Unknown`]: the
//! engine never invents a VRAM number or a throughput (tok/s) claim.
//!
//! All math is integer with documented, conservative headroom ratios
//! (`read_proc_meminfo` is the single IO site, `OVERHEAD_*` the budget model).
//! Every multiply/add on size-like inputs is saturating: untrusted model
//! sizes (disk bytes, header values, operator override `u64`s) may approach
//! `u64::MAX`, and a debug-build overflow panic must never be reachable from
//! scanned metadata. Saturating only clamps at `u64::MAX`; below that bound
//! every formula is unchanged.

use std::sync::LazyLock;

/// Detected accelerator family for budgeting. `Unknown` means "nothing was
/// positively detected"; it never degrades to `CpuOnly` (which asserts the
/// absence of a GPU) — that distinction keeps confidence honest.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AcceleratorKind {
    /// NVIDIA `CUDA` (vendor id `0x10de` in sysfs, or operator override).
    Cuda,
    /// AMD `ROCm`/HIP (vendor id `0x1002`, or operator override).
    Rocm,
    /// Apple Metal (macOS: unified memory, no separate VRAM budget).
    Metal,
    /// Vulkan-class accelerator declared by the operator override.
    Vulkan,
    /// Positively no discrete GPU (operator override only).
    CpuOnly,
    /// Nothing positively detected; no GPU budget is asserted.
    Unknown,
}

/// One machine snapshot: what [`detect_local_machine_profile`] could measure.
/// Every optionality is honest — `None` means "not detectable", never `0`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineProfile {
    /// `/proc/meminfo` `MemTotal` (Linux) or the equivalent; `None` elsewhere.
    pub total_ram_bytes: Option<u64>,
    /// `/proc/meminfo` `MemAvailable` (Linux); `None` when unreported.
    pub available_ram_bytes: Option<u64>,
    /// Dedicated accelerator memory in bytes; `None` unless positively
    /// detected (today: only the operator override hook).
    pub vram_bytes: Option<u64>,
    /// Logical CPU count (`std::thread::available_parallelism`).
    pub cpu_cores: Option<u32>,
    /// CPU architecture (`std::env::consts::ARCH`).
    pub cpu_arch: String,
    /// Detected accelerator family.
    pub accelerator: AcceleratorKind,
    /// `true` when CPU and GPU share one memory pool (Apple silicon).
    pub unified_memory: bool,
}

/// Dedicated-VRAM share the backend leaves usable for weights + cache.
const VRAM_USABLE_NUM: u64 = 85;
const VRAM_USABLE_DEN: u64 = 100;
/// Available-RAM share usable for weights + cache (OS, page cache, others).
const RAM_USABLE_NUM: u64 = 70;
const RAM_USABLE_DEN: u64 = 100;
/// When only `MemTotal` is reported (no `MemAvailable`), budget against this
/// conservative share of total instead of pretending availability is known.
const RAM_TOTAL_FALLBACK_NUM: u64 = 50;
const RAM_TOTAL_FALLBACK_DEN: u64 = 100;
/// Non-weight runtime overhead (KV cache at a modest context, activations,
/// compute buffers) as a share of weight bytes.
const OVERHEAD_NUM: u64 = 20;
const OVERHEAD_DEN: u64 = 100;
/// Extra overhead share once the context is long (KV cache grows linearly
/// and can rival the weights at 100k-token contexts).
const LONG_CONTEXT_EXTRA_NUM: u64 = 25;
const LONG_CONTEXT_EXTRA_DEN: u64 = 100;
/// Context at/below which the plain overhead share already covers the KV cache.
const MODEST_CONTEXT: u64 = 8_192;
/// `MoE` share assumed resident in VRAM (active experts + attention + KV).
const MOE_HOT_NUM: u64 = 30;
const MOE_HOT_DEN: u64 = 100;

impl MachineProfile {
    /// Usable GPU byte budget: dedicated VRAM with headroom for the backend,
    /// or the shared RAM pool on unified-memory machines. `None` when no GPU
    /// budget can be asserted.
    #[must_use]
    pub fn gpu_budget_bytes(&self) -> Option<u64> {
        if self.unified_memory {
            return self.unified_ram_budget_bytes();
        }
        self.vram_bytes
            .map(|vram| vram.saturating_mul(VRAM_USABLE_NUM) / VRAM_USABLE_DEN)
            .filter(|budget| *budget > 0)
    }

    /// Usable RAM byte budget for weights + cache: available RAM with an OS
    /// headroom, or a conservative fraction of total RAM when only the total
    /// is reported. `None` when neither was measured.
    #[must_use]
    pub fn unified_ram_budget_bytes(&self) -> Option<u64> {
        if let Some(available) = self.available_ram_bytes {
            return Some(available.saturating_mul(RAM_USABLE_NUM) / RAM_USABLE_DEN)
                .filter(|budget| *budget > 0);
        }
        self.total_ram_bytes
            .map(|total| {
                (total.saturating_mul(RAM_TOTAL_FALLBACK_NUM) / RAM_TOTAL_FALLBACK_DEN)
                    .saturating_mul(RAM_USABLE_NUM)
                    / RAM_USABLE_DEN
            })
            .filter(|budget| *budget > 0)
    }
}

/// One model's facts for fitting; built from a [`crate::CatalogEntry`] or
/// explicit metadata. `quantization` is a llama.cpp weight-quant label when
/// known (`probe_quant_label`), `split_parts` the grouped split-GGUF count.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelFitInput {
    /// Registry slug being analyzed.
    pub slug: String,
    /// Modality label (`llm`, `sd`, …; see `ModelKind` serialization).
    pub kind: String,
    /// Total weight bytes on disk (sum across split parts).
    pub bytes: u64,
    /// GGUF `general.architecture`, when the header declared one.
    pub architecture: Option<String>,
    /// GGUF quant label, when the header carries a known `general.file_type`.
    pub quantization: Option<String>,
    /// Training context length from the header, when present.
    pub context_length: Option<u64>,
    /// Parameter-count hint in raw parameters, when derivable. Currently
    /// always `None` (GGUF headers do not carry a parameter count).
    pub parameter_count_hint: Option<u64>,
    /// Mixture-of-experts signal: architecture ids that name `MoE` variants.
    pub is_moe: bool,
    /// Number of split-GGUF parts grouped into this entry (`1` when single).
    pub split_parts: u32,
}

impl ModelFitInput {
    /// Build an input from one scanned catalog entry. Quantization and the
    /// `MoE` signal come from the probed GGUF header; absent headers leave both
    /// unset rather than guessing from file names.
    #[must_use]
    pub fn from_catalog_entry(entry: &crate::CatalogEntry) -> Self {
        let (architecture, quantization, context_length) = match &entry.metadata {
            Some(crate::ModelFileMetadata::Gguf(gguf)) => (
                gguf.architecture.clone(),
                gguf.quant_label().map(str::to_owned),
                gguf.context_length,
            ),
            _ => (None, None, None),
        };
        Self {
            slug: entry.slug.clone(),
            kind: kind_label(entry.kind),
            bytes: entry.bytes,
            is_moe: Self::moe_from_architecture(architecture.as_deref()),
            architecture,
            quantization,
            context_length,
            parameter_count_hint: None,
            split_parts: u32::try_from(entry.components.len())
                .unwrap_or(u32::MAX)
                .max(1),
        }
    }

    /// Conservative `MoE` signal: the architecture id names an `MoE` variant
    /// (`moe`/`mixture`) or a known MoE-only family (`mixtral`). GGUF
    /// headers do not carry an expert count, so a non-matching name is
    /// `false`, never a guess.
    #[must_use]
    pub fn moe_from_architecture(architecture: Option<&str>) -> bool {
        architecture.is_some_and(|arch| {
            let arch = arch.to_ascii_lowercase();
            arch.contains("moe") || arch.contains("mixture") || arch.contains("mixtral")
        })
    }
}

/// Modality label matching the catalog's `ModelKind` wire serialization.
fn kind_label(kind: crate::ModelKind) -> String {
    serde_json::to_value(kind)
        .ok()
        .and_then(|value| value.as_str().map(str::to_owned))
        .unwrap_or_else(|| "unknown".to_owned())
}

/// Verdict band for one fit analysis, ordered best to worst.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum FitLevel {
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

impl FitLevel {
    /// The worse of two band verdicts (per-side composition for split modes).
    #[must_use]
    pub fn worst(self, other: Self) -> Self {
        if other > self { other } else { self }
    }
}

/// Recommended execution mode for the model on this machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunMode {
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

/// How grounded the report is. `Measured` budgets come from directly
/// detected hardware quantities; `Estimated` from conservative fractions of
/// a total; `Unknown` when a load-bearing quantity was undetectable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FitConfidence {
    /// Binding budgets were directly measured (VRAM and/or available RAM).
    Measured,
    /// Binding budget derived conservatively from reported totals, or a
    /// positively GPU-less machine estimated from RAM alone.
    Estimated,
    /// A load-bearing quantity (e.g. the GPU) was undetectable.
    Unknown,
}

impl FitConfidence {
    /// Split modes bind both pools; RAM side confidence joins the verdict.
    fn worst_ram(self, ram: Option<u64>, profile: &MachineProfile) -> Self {
        match ram {
            Some(_) if profile.available_ram_bytes.is_some() => self,
            _ => FitConfidence::Estimated,
        }
    }
}

/// Deterministic fit verdict for one model against one machine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FitReport {
    /// Registry slug analyzed.
    pub slug: String,
    /// Verdict band.
    pub fit_level: FitLevel,
    /// Recommended execution mode.
    pub run_mode: RunMode,
    /// How grounded the verdict is.
    pub confidence: FitConfidence,
    /// Estimated resident bytes: weights + documented overhead share.
    pub required_bytes: u64,
    /// The budget the verdict band was computed against (`None` when no
    /// budget could be asserted; for split modes the combined pool).
    pub available_bytes: Option<u64>,
    /// Usable accelerator budget (`None` when no GPU budget is asserted).
    pub vram_budget_bytes: Option<u64>,
    /// Usable RAM budget (`None` when RAM was never reported).
    pub ram_budget_bytes: Option<u64>,
    /// Lower-rung quant to try when the current one does not fit; emitted
    /// only when the header names a known quant and the step fits.
    pub recommended_quant: Option<String>,
    /// Halved context to try when the KV cache breaks the budget; emitted
    /// only when the header carries a context length and the halved one fits.
    pub recommended_context: Option<u64>,
    /// Every heuristic the verdict rests on, in words.
    pub assumptions: Vec<String>,
    /// Why recommendations were withheld, and what drove the band.
    pub reasons: Vec<String>,
}

/// Analyze one model against one machine profile. Deterministic: the same
/// inputs always produce the same report (pure function, no IO).
#[must_use]
#[allow(clippy::too_many_lines)] // one documented decision branch per arm
pub fn analyze_fit(profile: &MachineProfile, input: &ModelFitInput) -> FitReport {
    let mut assumptions = Vec::new();
    let mut reasons = Vec::new();
    assumptions.push(format!(
        "runtime overhead: {OVERHEAD_NUM}% of weight bytes (KV cache at a modest context, activations, compute buffers)"
    ));
    if let Some(ctx) = input.context_length.filter(|&ctx| ctx > MODEST_CONTEXT) {
        assumptions.push(format!(
            "context {ctx} > {MODEST_CONTEXT}: +{LONG_CONTEXT_EXTRA_NUM}% overhead for the longer KV cache"
        ));
    }

    let ram_budget = profile.unified_ram_budget_bytes();
    let gpu_budget = profile.gpu_budget_bytes();
    let overhead = overhead_bytes(input.bytes, input.context_length);
    let required = input.bytes.saturating_add(overhead);

    // Zero-size or no budget at all: nothing to assert.
    if input.bytes == 0 || (gpu_budget.is_none() && ram_budget.is_none()) {
        if input.bytes == 0 {
            reasons.push(
                "model size unknown (no bytes on disk or header): fit cannot be assessed"
                    .to_owned(),
            );
        } else {
            reasons.push(
                "neither RAM nor VRAM could be measured on this machine: no budget to compare against"
                    .to_owned(),
            );
        }
        return FitReport {
            slug: input.slug.clone(),
            fit_level: FitLevel::Unknown,
            run_mode: RunMode::Unknown,
            confidence: FitConfidence::Unknown,
            required_bytes: required,
            available_bytes: None,
            vram_budget_bytes: gpu_budget,
            ram_budget_bytes: ram_budget,
            recommended_quant: None,
            recommended_context: None,
            assumptions,
            reasons,
        };
    }

    let (level, mode, budget, confidence) = if let Some(gpu) = gpu_budget {
        // Admit the Marginal band: at most 15% over the VRAM budget still
        // runs on the GPU; beyond it the split/offload paths decide.
        if required.saturating_mul(100) <= gpu.saturating_mul(115) {
            (
                band(required, gpu),
                RunMode::Gpu,
                gpu,
                gpu_confidence(profile),
            )
        } else if input.is_moe && moe_fits(input, gpu, ram_budget, overhead) {
            (
                band(required, gpu.saturating_add(ram_budget.unwrap_or_default())),
                RunMode::MoeOffload,
                gpu,
                gpu_confidence(profile).worst_ram(ram_budget, profile),
            )
        } else if let Some(ram) = ram_budget {
            cpu_split_verdict(profile, required, gpu, ram, &mut assumptions)
        } else {
            (
                FitLevel::TooTight,
                RunMode::Unknown,
                gpu,
                gpu_confidence(profile),
            )
        }
    } else if let Some(ram) = ram_budget {
        // GPU never positively budgeted: degrade honestly.
        if profile.accelerator == AcceleratorKind::CpuOnly {
            assumptions.push(
                "no GPU declared for this machine (CpuOnly): verdict is a CPU/RAM estimate"
                    .to_owned(),
            );
            (
                band(required, ram),
                RunMode::Cpu,
                ram,
                FitConfidence::Estimated,
            )
        } else {
            if profile.accelerator == AcceleratorKind::Unknown {
                assumptions.push(
                    "GPU undetectable and no operator override: only a CPU/RAM estimate is offered"
                        .to_owned(),
                );
            }
            (
                band(required, ram),
                RunMode::Cpu,
                ram,
                FitConfidence::Unknown,
            )
        }
    } else {
        (
            FitLevel::Unknown,
            RunMode::Unknown,
            0,
            FitConfidence::Unknown,
        )
    };

    let (recommended_quant, recommended_context) =
        recommendations(input, budget, level, &mut reasons);

    FitReport {
        slug: input.slug.clone(),
        fit_level: level,
        run_mode: mode,
        confidence,
        required_bytes: required,
        available_bytes: (level != FitLevel::Unknown).then_some(budget),
        vram_budget_bytes: gpu_budget,
        ram_budget_bytes: ram_budget,
        recommended_quant,
        recommended_context,
        assumptions,
        reasons,
    }
}

/// Conservative `MoE` check: hot share + KV in VRAM, remaining experts in RAM.
fn moe_fits(input: &ModelFitInput, gpu: u64, ram: Option<u64>, overhead: u64) -> bool {
    let Some(ram) = ram else { return false };
    let hot_share = input.bytes.saturating_mul(MOE_HOT_NUM) / MOE_HOT_DEN;
    let hot = hot_share.saturating_add(overhead);
    let cold = input.bytes.saturating_sub(hot_share);
    hot <= gpu && cold <= ram
}

/// VRAM too small for the whole model: CPU-only when RAM alone fits, else the
/// CPU+GPU split when the combined pool fits (split inference is at best Good).
fn cpu_split_verdict(
    _profile: &MachineProfile,
    required: u64,
    gpu: u64,
    ram: u64,
    assumptions: &mut Vec<String>,
) -> (FitLevel, RunMode, u64, FitConfidence) {
    let confidence = FitConfidence::Measured;
    if required <= ram {
        assumptions.push(
            "weights exceed the VRAM budget: verdict is the CPU/RAM estimate, not GPU residency"
                .to_owned(),
        );
        return (band(required, ram), RunMode::Cpu, ram, confidence);
    }
    assumptions.push(
        "weights exceed VRAM alone: split inference assumed (partial GPU residency + RAM)"
            .to_owned(),
    );
    let combined = gpu.saturating_add(ram);
    let level = if required > combined {
        FitLevel::TooTight
    } else {
        band(required, combined).worst(FitLevel::Good)
    };
    (level, RunMode::CpuGpu, combined, confidence)
}

/// Band against one budget: Perfect with at least 15% headroom, Good within
/// it, Marginal up to 15% over, `TooTight` beyond.
fn band(required: u64, budget: u64) -> FitLevel {
    if required.saturating_mul(100) <= budget.saturating_mul(85) {
        FitLevel::Perfect
    } else if required <= budget {
        FitLevel::Good
    } else if required.saturating_mul(100) <= budget.saturating_mul(115) {
        FitLevel::Marginal
    } else {
        FitLevel::TooTight
    }
}

/// Confidence when a GPU budget binds: Measured (dedicated VRAM detected, or
/// unified memory measured as RAM) — the GPU path never runs unmeasured.
fn gpu_confidence(profile: &MachineProfile) -> FitConfidence {
    if profile.unified_memory || profile.vram_bytes.is_some() {
        FitConfidence::Measured
    } else {
        FitConfidence::Unknown
    }
}

/// Runtime overhead in bytes: the base share plus the long-context extra.
fn overhead_bytes(bytes: u64, context_length: Option<u64>) -> u64 {
    let mut overhead = bytes.saturating_mul(OVERHEAD_NUM) / OVERHEAD_DEN;
    if context_length.is_some_and(|ctx| ctx > MODEST_CONTEXT) {
        overhead = overhead
            .saturating_add(bytes.saturating_mul(LONG_CONTEXT_EXTRA_NUM) / LONG_CONTEXT_EXTRA_DEN);
    }
    overhead
}

/// Known llama.cpp quants, highest bits-per-weight first (bpw x10, integer).
const QUANT_LADDER: [(&str, u64); 9] = [
    ("F16", 160),
    ("Q8_0", 85),
    ("Q6_K", 66),
    ("Q5_K_M", 57),
    ("Q4_K_M", 48),
    ("Q4_0", 45),
    ("Q3_K_M", 39),
    ("Q3_K_S", 35),
    ("Q2_K", 26),
];

/// Deterministic recommendations, emitted only when the input metadata
/// supports them; otherwise `None` with an explicit reason in `reasons`.
fn recommendations(
    input: &ModelFitInput,
    budget: u64,
    level: FitLevel,
    reasons: &mut Vec<String>,
) -> (Option<String>, Option<u64>) {
    if level != FitLevel::TooTight || budget == 0 {
        return (None, None);
    }
    // Quant step-down: only from a header-named known quant, only when the
    // stepped bytes actually fit the binding budget.
    let quant = input.quantization.as_deref().and_then(|current| {
        let (idx, &(_, cur_bpw)) = QUANT_LADDER
            .iter()
            .enumerate()
            .find(|&(_, (name, _))| *name == current)?;
        QUANT_LADDER[idx + 1..].iter().find_map(|(name, bpw)| {
            let weights = input.bytes.saturating_mul(*bpw) / cur_bpw;
            let scaled = weights.saturating_add(overhead_bytes(weights, input.context_length));
            (scaled <= budget).then(|| (*name).to_owned())
        })
    });
    if quant.is_none() {
        reasons.push(
            "no known quant label in the header (or no lower rung fits): no quant step-down recommended"
                .to_owned(),
        );
    }
    // Context halving: only when the header carries a training context and
    // the halved KV overhead brings the total under the binding budget.
    let context = input
        .context_length
        .filter(|&ctx| ctx > 2_048)
        .and_then(|ctx| {
            let half = ctx / 2;
            let shrunk = input
                .bytes
                .saturating_add(overhead_bytes(input.bytes, Some(half)));
            (shrunk <= budget).then_some(half)
        });
    if context.is_none() {
        reasons.push(
            "no training context in the header (or the halved context still does not fit): no context reduction recommended"
                .to_owned(),
        );
    }
    (quant, context)
}

/// Operator override env hook: explicit accelerator family. The only way to
/// reach `CpuOnly` or `Vulkan` (sysfs probes never assert absence).
const ENV_ACCELERATOR: &str = "HONKBOX_FIT_ACCELERATOR";
/// Operator override env hook: dedicated VRAM bytes (parsed as `u64`).
const ENV_VRAM_BYTES: &str = "HONKBOX_FIT_VRAM_BYTES";
/// Operator override env hook: force the unified-memory flag (`1`/`0`).
const ENV_UNIFIED_MEMORY: &str = "HONKBOX_FIT_UNIFIED_MEMORY";

/// Detect the local machine profile. Pure-local probe: `/proc/meminfo` on
/// Linux, `std::thread::available_parallelism`, `std::env::consts::ARCH`, an
/// optional sysfs GPU-vendor peek, and the documented env overrides. No
/// network, no external commands. Undetectable quantities stay `None` /
/// [`AcceleratorKind::Unknown`].
#[must_use]
pub fn detect_local_machine_profile() -> MachineProfile {
    let (total, available) = read_proc_meminfo();
    let mut profile = MachineProfile {
        total_ram_bytes: *total,
        available_ram_bytes: *available,
        vram_bytes: None,
        cpu_cores: std::thread::available_parallelism()
            .ok()
            .map(|count| u32::try_from(count.get()).unwrap_or(u32::MAX)),
        cpu_arch: std::env::consts::ARCH.to_owned(),
        accelerator: detect_accelerator(),
        unified_memory: std::env::consts::OS == "macos" && std::env::consts::ARCH == "aarch64",
    };
    apply_env_overrides(
        &mut profile,
        std::env::var(ENV_ACCELERATOR).ok().as_deref(),
        std::env::var(ENV_VRAM_BYTES).ok().as_deref(),
        std::env::var(ENV_UNIFIED_MEMORY).ok().as_deref(),
    );
    profile
}

/// Apply the documented operator overrides to a profile (pure; testable
/// without touching process env).
fn apply_env_overrides(
    profile: &mut MachineProfile,
    accelerator: Option<&str>,
    vram: Option<&str>,
    unified: Option<&str>,
) {
    if let Some(kind) = accelerator.and_then(parse_accelerator) {
        profile.accelerator = kind;
    }
    if let Some(vram) = vram.and_then(|raw| raw.trim().parse::<u64>().ok()) {
        profile.vram_bytes = Some(vram);
    }
    if let Some(flag) = unified.map(str::trim) {
        if flag == "1" || flag.eq_ignore_ascii_case("true") {
            profile.unified_memory = true;
        } else if flag == "0" || flag.eq_ignore_ascii_case("false") {
            profile.unified_memory = false;
        }
    }
}

/// Parse an operator override into an accelerator kind; unknown text is
/// ignored (the detection result stands), never misread as `CpuOnly`.
fn parse_accelerator(raw: &str) -> Option<AcceleratorKind> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "cuda" => Some(AcceleratorKind::Cuda),
        "rocm" | "hip" => Some(AcceleratorKind::Rocm),
        "metal" => Some(AcceleratorKind::Metal),
        "vulkan" => Some(AcceleratorKind::Vulkan),
        "cpu" | "cpu-only" | "none" => Some(AcceleratorKind::CpuOnly),
        _ => None,
    }
}

/// Positive GPU detection without external commands: sysfs DRM vendor ids.
/// On non-Linux (and when the sysfs layout is absent) the answer is
/// [`AcceleratorKind::Unknown`], never an assumed `CpuOnly`.
fn detect_accelerator() -> AcceleratorKind {
    if std::env::consts::OS == "macos" {
        return AcceleratorKind::Metal;
    }
    if std::env::consts::OS != "linux" {
        return AcceleratorKind::Unknown;
    }
    match std::fs::read_dir("/sys/class/drm") {
        Ok(entries) => {
            for entry in entries.flatten() {
                let vendor = entry.path().join("device/vendor");
                if let Ok(text) = std::fs::read_to_string(vendor) {
                    match text.trim() {
                        "0x10de" => return AcceleratorKind::Cuda,
                        "0x1002" => return AcceleratorKind::Rocm,
                        _ => {}
                    }
                }
            }
            AcceleratorKind::Unknown
        }
        Err(_) => AcceleratorKind::Unknown,
    }
}

/// `/proc/meminfo` `MemTotal` + `MemAvailable` in bytes; both `None` when the
/// file is absent (non-Linux) or a line is unreported. Cached per process:
/// a refresh of the catalog rescans everything anyway.
fn read_proc_meminfo() -> &'static (Option<u64>, Option<u64>) {
    static MEMINFO: LazyLock<(Option<u64>, Option<u64>)> = LazyLock::new(|| {
        let Ok(text) = std::fs::read_to_string("/proc/meminfo") else {
            return (None, None);
        };
        let field = |name: &str| {
            text.lines().find_map(|line| {
                let value = line.strip_prefix(name)?.trim_start().strip_suffix(" kB")?;
                value
                    .trim()
                    .parse::<u64>()
                    .ok()
                    .map(|kib| kib.saturating_mul(1_024))
            })
        };
        (field("MemTotal:"), field("MemAvailable:"))
    });
    &MEMINFO
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 8 GiB machine with a 8 GiB GPU, both fully measured.
    fn gpu_profile(vram: u64, ram: u64, available: Option<u64>) -> MachineProfile {
        MachineProfile {
            total_ram_bytes: Some(ram),
            available_ram_bytes: available.or(Some(ram)),
            vram_bytes: Some(vram),
            cpu_cores: Some(8),
            cpu_arch: "x86_64".to_owned(),
            accelerator: AcceleratorKind::Cuda,
            unified_memory: false,
        }
    }

    fn input(bytes: u64) -> ModelFitInput {
        ModelFitInput {
            slug: "llm:test.gguf".to_owned(),
            kind: "llm".to_owned(),
            bytes,
            architecture: Some("llama".to_owned()),
            quantization: None,
            context_length: None,
            parameter_count_hint: None,
            is_moe: false,
            split_parts: 1,
        }
    }

    fn ram_only(available: u64) -> MachineProfile {
        MachineProfile {
            total_ram_bytes: Some(available * 2),
            available_ram_bytes: Some(available),
            vram_bytes: None,
            cpu_cores: Some(4),
            cpu_arch: "x86_64".to_owned(),
            accelerator: AcceleratorKind::CpuOnly,
            unified_memory: false,
        }
    }

    #[test]
    fn perfect_band_has_fifteen_percent_headroom() {
        let profile = gpu_profile(17_000_000_000, 32_000_000_000, None);
        // 10 GiB weights -> 12 GiB required vs 14.45 GiB VRAM budget: perfect.
        let weights = 10 * 1_000_000_000;
        let report = analyze_fit(&profile, &input(weights));
        assert_eq!(report.fit_level, FitLevel::Perfect);
        assert_eq!(report.run_mode, RunMode::Gpu);
        assert_eq!(report.confidence, FitConfidence::Measured);
        assert_eq!(report.required_bytes, weights + weights * 20 / 100);
        assert_eq!(report.vram_budget_bytes, Some(17_000_000_000 * 85 / 100));
    }

    #[test]
    fn good_band_fits_budget_exactly() {
        // 4250 bytes -> 5100 required == the 5100 VRAM budget exactly.
        let profile = gpu_profile(6_000, 32_000_000_000, None);
        let report = analyze_fit(&profile, &input(4_250));
        assert_eq!(report.fit_level, FitLevel::Good);
        assert_eq!(report.run_mode, RunMode::Gpu);
    }

    #[test]
    fn marginal_band_is_up_to_fifteen_percent_over() {
        let profile = gpu_profile(6_000, 32_000_000_000, None);
        // 4400 bytes -> 5280 required = 103.5% of the 5100 budget: marginal.
        let report = analyze_fit(&profile, &input(4_400));
        assert_eq!(report.fit_level, FitLevel::Marginal);
        assert_eq!(report.run_mode, RunMode::Gpu);
    }

    #[test]
    fn too_tight_gpu_falls_back_to_cpu_when_ram_fits() {
        // 4 GiB weights -> 4.8 GiB required; 1 GiB VRAM budget, big RAM.
        let profile = gpu_profile(1_000_000_000, 64_000_000_000, Some(32_000_000_000));
        let report = analyze_fit(&profile, &input(4_000_000_000));
        assert_eq!(report.fit_level, FitLevel::Perfect);
        assert_eq!(report.run_mode, RunMode::Cpu);
        assert_eq!(report.confidence, FitConfidence::Measured);
        assert!(
            report
                .assumptions
                .iter()
                .any(|line| line.contains("CPU/RAM estimate"))
        );
    }

    #[test]
    fn cpu_gpu_split_when_neither_pool_fits_alone() {
        // 4 GiB weights -> 4.8 GiB required; 3 GiB VRAM + 3 GiB RAM budget.
        let profile = gpu_profile(3_000_000_000, 8_000_000_000, Some(4_000_000_000));
        let report = analyze_fit(&profile, &input(4_000_000_000));
        assert_eq!(report.run_mode, RunMode::CpuGpu);
        assert_eq!(report.fit_level, FitLevel::Good);
        assert_eq!(
            report.available_bytes,
            Some(3_000_000_000 * 85 / 100 + 4_000_000_000 * 70 / 100)
        );
    }

    #[test]
    fn too_tight_when_every_pool_is_exceeded() {
        let profile = gpu_profile(1_000, 1_000, Some(1_000));
        let report = analyze_fit(&profile, &input(10_000_000));
        assert_eq!(report.fit_level, FitLevel::TooTight);
        assert_eq!(report.run_mode, RunMode::CpuGpu);
    }

    #[test]
    fn moe_offload_when_hot_layers_fit_vram() {
        // 10 GiB `MoE` weights, 20% overhead -> hot 5 GiB fits the 6.8 GiB
        // VRAM budget; cold 7 GiB fits the 22.4 GiB RAM budget.
        let profile = gpu_profile(8_000_000_000, 64_000_000_000, Some(32_000_000_000));
        let mut model = input(10_000_000_000);
        model.is_moe = true;
        let report = analyze_fit(&profile, &model);
        assert_eq!(report.run_mode, RunMode::MoeOffload);
        assert_eq!(report.confidence, FitConfidence::Measured);
    }

    #[test]
    fn non_moe_never_offloads() {
        let profile = gpu_profile(8_000_000_000, 64_000_000_000, Some(32_000_000_000));
        // 20 GiB weights -> 24 GiB required: too big for VRAM, too big for
        // the RAM budget alone, fits only as a split.
        let report = analyze_fit(&profile, &input(20_000_000_000));
        assert_ne!(report.run_mode, RunMode::MoeOffload);
        assert_eq!(report.run_mode, RunMode::CpuGpu);
    }

    #[test]
    fn unknown_gpu_degrades_to_unknown_confidence() {
        let profile = MachineProfile {
            total_ram_bytes: Some(64_000_000_000),
            available_ram_bytes: Some(32_000_000_000),
            vram_bytes: None,
            cpu_cores: Some(8),
            cpu_arch: "x86_64".to_owned(),
            accelerator: AcceleratorKind::Unknown,
            unified_memory: false,
        };
        let report = analyze_fit(&profile, &input(1_000_000_000));
        assert_eq!(report.run_mode, RunMode::Cpu);
        assert_eq!(report.confidence, FitConfidence::Unknown);
        assert_eq!(report.vram_budget_bytes, None);
        assert!(
            report
                .assumptions
                .iter()
                .any(|line| line.contains("GPU undetectable"))
        );
    }

    #[test]
    fn cpu_only_machine_estimates_from_ram() {
        let report = analyze_fit(&ram_only(32_000_000_000), &input(1_000_000_000));
        assert_eq!(report.run_mode, RunMode::Cpu);
        assert_eq!(report.confidence, FitConfidence::Estimated);
        assert!(
            report
                .assumptions
                .iter()
                .any(|line| line.contains("CpuOnly"))
        );
    }

    #[test]
    fn unified_memory_metal_budgets_from_ram() {
        let profile = MachineProfile {
            total_ram_bytes: Some(32_000_000_000),
            available_ram_bytes: Some(16_000_000_000),
            vram_bytes: None,
            cpu_cores: Some(10),
            cpu_arch: "aarch64".to_owned(),
            accelerator: AcceleratorKind::Metal,
            unified_memory: true,
        };
        let report = analyze_fit(&profile, &input(2_000_000_000));
        assert_eq!(report.run_mode, RunMode::Gpu);
        assert_eq!(report.confidence, FitConfidence::Measured);
        assert_eq!(report.vram_budget_bytes, Some(16_000_000_000 * 70 / 100));
    }

    #[test]
    fn long_context_adds_documented_overhead() {
        let profile = gpu_profile(6_300, 2_000, Some(1_000));
        let mut model = input(5_000);
        model.context_length = Some(32_768);
        let report = analyze_fit(&profile, &model);
        // 5000 + 20% + 25% = 7250: over every budget (5355 VRAM + 700 RAM).
        assert_eq!(report.required_bytes, 7_250);
        assert_eq!(report.fit_level, FitLevel::TooTight);
    }

    #[test]
    fn recommendations_only_fire_with_metadata_support() {
        let profile = gpu_profile(1_000_000, 8_000_000, Some(4_000_000));
        // No quant, no context: both withheld with explicit reasons.
        let report = analyze_fit(&profile, &input(4_000_000));
        assert_eq!(report.fit_level, FitLevel::TooTight);
        assert_eq!(report.recommended_quant, None);
        assert_eq!(report.recommended_context, None);
        assert_eq!(report.reasons.len(), 2);
    }

    #[test]
    fn quant_step_down_recommends_the_fitting_rung() {
        let profile = gpu_profile(1_000_000, 2_000_000, Some(1_000_000));
        let mut model = input(1_500_000);
        model.quantization = Some("Q4_0".to_owned());
        let report = analyze_fit(&profile, &model);
        // 1.5M at Q4_0 -> required 1.8M > the 1.55M combined budget. Q3_K_M
        // scales to 1.56M (still over); Q3_K_S scales to 1.4M: fits.
        assert_eq!(report.fit_level, FitLevel::TooTight);
        assert_eq!(report.recommended_quant.as_deref(), Some("Q3_K_S"));
    }

    #[test]
    fn context_halving_recommends_when_it_fits() {
        let profile = gpu_profile(1_400_000, 4_000_000, Some(300_000));
        let mut model = input(1_000_000);
        model.context_length = Some(16_384);
        let report = analyze_fit(&profile, &model);
        // 1M + 45% (long context) = 1.45M > the 1.4M combined budget; the
        // halved context drops the +25%: 1.2M <= 1.4M. Recommended.
        assert_eq!(report.fit_level, FitLevel::TooTight);
        assert_eq!(report.recommended_context, Some(8_192));
    }

    #[test]
    fn zero_byte_model_is_unknown() {
        let report = analyze_fit(&gpu_profile(8_000_000_000, 32_000_000_000, None), &input(0));
        assert_eq!(report.fit_level, FitLevel::Unknown);
        assert_eq!(report.run_mode, RunMode::Unknown);
        assert_eq!(report.confidence, FitConfidence::Unknown);
        assert_eq!(report.available_bytes, None);
    }

    #[test]
    fn no_memory_at_all_is_unknown() {
        let profile = MachineProfile {
            total_ram_bytes: None,
            available_ram_bytes: None,
            vram_bytes: None,
            cpu_cores: Some(4),
            cpu_arch: "x86_64".to_owned(),
            accelerator: AcceleratorKind::Unknown,
            unified_memory: false,
        };
        let report = analyze_fit(&profile, &input(1_000));
        assert_eq!(report.fit_level, FitLevel::Unknown);
        assert_eq!(report.confidence, FitConfidence::Unknown);
    }

    #[test]
    fn analysis_is_deterministic() {
        let profile = gpu_profile(8_000_000_000, 32_000_000_000, None);
        let mut model = input(5_000_000_000);
        model.quantization = Some("Q8_0".to_owned());
        model.context_length = Some(40_960);
        let first = analyze_fit(&profile, &model);
        let second = analyze_fit(&profile, &model);
        assert_eq!(first, second);
    }

    #[test]
    fn detection_never_panics_and_never_invents_vram() {
        let profile = detect_local_machine_profile();
        assert_ne!(profile.cpu_arch, "");
        // No sysfs/env VRAM probe can assert a byte count: only the override
        // hook may, and this test runs without it.
        if std::env::var("HONKBOX_FIT_VRAM_BYTES").is_err() {
            assert_eq!(profile.vram_bytes, None);
        }
    }

    #[test]
    fn env_overrides_are_pure_and_conservative() {
        let mut profile = ram_only(1_000);
        apply_env_overrides(&mut profile, Some("cuda"), Some("4096"), Some("1"));
        assert_eq!(profile.accelerator, AcceleratorKind::Cuda);
        assert_eq!(profile.vram_bytes, Some(4_096));
        assert!(profile.unified_memory);
        // Unknown accelerator text is ignored, never read as CpuOnly.
        let mut other = ram_only(1_000);
        apply_env_overrides(&mut other, Some("toaster"), None, None);
        assert_eq!(other.accelerator, AcceleratorKind::CpuOnly);
    }

    #[test]
    fn moe_signal_is_conservative() {
        assert!(ModelFitInput::moe_from_architecture(Some(
            "Qwen3MoeForCausalLM"
        )));
        assert!(ModelFitInput::moe_from_architecture(Some("mixtral")));
        assert!(!ModelFitInput::moe_from_architecture(Some("llama")));
        assert!(!ModelFitInput::moe_from_architecture(None));
    }

    #[test]
    fn total_ram_fallback_is_conservative() {
        let profile = MachineProfile {
            total_ram_bytes: Some(10_000),
            available_ram_bytes: None,
            vram_bytes: None,
            cpu_cores: None,
            cpu_arch: "x86_64".to_owned(),
            accelerator: AcceleratorKind::CpuOnly,
            unified_memory: false,
        };
        // 50% of total, then 70% usable: 3500.
        assert_eq!(profile.unified_ram_budget_bytes(), Some(3_500));
    }

    /// Profile with huge but finite budgets so only the model size drives
    /// the verdict into `TooTight`.
    fn overflow_profile() -> MachineProfile {
        gpu_profile(17_000_000_000, 64_000_000_000, Some(32_000_000_000))
    }

    #[test]
    fn max_u64_model_bytes_saturates_without_panic() {
        for bytes in [u64::MAX, u64::MAX - 1] {
            // Plain arm: required = bytes + 20% overhead, saturating at MAX.
            let report = analyze_fit(&overflow_profile(), &input(bytes));
            assert_eq!(report.required_bytes, u64::MAX);
            assert_eq!(report.fit_level, FitLevel::TooTight);
            assert_eq!(report.run_mode, RunMode::CpuGpu);
            // Recommendations run on the TooTight path: every rung saturates
            // over the budget, so both stay withheld.
            let mut quant = input(bytes);
            quant.quantization = Some("Q8_0".to_owned());
            let report = analyze_fit(&overflow_profile(), &quant);
            assert_eq!(report.required_bytes, u64::MAX);
            assert_eq!(report.recommended_quant, None);
            let mut ctx = input(bytes);
            ctx.context_length = Some(16_384);
            let report = analyze_fit(&overflow_profile(), &ctx);
            assert_eq!(report.required_bytes, u64::MAX);
            assert_eq!(report.recommended_context, None);
            // MoE arm: hot share + overhead also saturate, never panic.
            let mut moe = input(bytes);
            moe.is_moe = true;
            let report = analyze_fit(&overflow_profile(), &moe);
            assert_eq!(report.required_bytes, u64::MAX);
            assert_eq!(report.fit_level, FitLevel::TooTight);
        }
    }

    #[test]
    fn sub_overflow_boundary_matches_hand_computed_formulas() {
        // Formulas unchanged below the overflow bound, computed by hand:
        //   overhead = bytes * 20 / 100
        //   required = bytes + overhead
        //   gpu budget = 17e9 * 85 / 100 = 14_450_000_000
        //   ram budget = 32e9 * 70 / 100 = 22_400_000_000
        //   combined   = 36_850_000_000
        // 8e17 -> required 9.6e17; 9e17 -> required 1.08e18. Both exceed
        // combined, so the verdict is TooTight on the CpuGpu split with
        // available_bytes == combined.
        for (bytes, required) in [
            (800_000_000_000_000_000, 960_000_000_000_000_000),
            (900_000_000_000_000_000, 1_080_000_000_000_000_000),
        ] {
            let report = analyze_fit(&overflow_profile(), &input(bytes));
            assert_eq!(report.required_bytes, required);
            assert_eq!(report.fit_level, FitLevel::TooTight);
            assert_eq!(report.run_mode, RunMode::CpuGpu);
            assert_eq!(report.available_bytes, Some(36_850_000_000));
        }
    }

    // --- wave26 F3: env-override hardening (pure, no env mutation, no IO) ---

    #[test]
    fn parse_accelerator_covers_every_documented_spelling() {
        assert_eq!(parse_accelerator("cuda"), Some(AcceleratorKind::Cuda));
        assert_eq!(parse_accelerator("rocm"), Some(AcceleratorKind::Rocm));
        assert_eq!(parse_accelerator("hip"), Some(AcceleratorKind::Rocm));
        assert_eq!(parse_accelerator("metal"), Some(AcceleratorKind::Metal));
        assert_eq!(parse_accelerator("vulkan"), Some(AcceleratorKind::Vulkan));
        assert_eq!(parse_accelerator("cpu"), Some(AcceleratorKind::CpuOnly));
        assert_eq!(
            parse_accelerator("cpu-only"),
            Some(AcceleratorKind::CpuOnly)
        );
        assert_eq!(parse_accelerator("none"), Some(AcceleratorKind::CpuOnly));
    }

    #[test]
    fn parse_accelerator_is_case_and_whitespace_insensitive() {
        assert_eq!(parse_accelerator("HIP"), Some(AcceleratorKind::Rocm));
        assert_eq!(
            parse_accelerator("  None  "),
            Some(AcceleratorKind::CpuOnly)
        );
        assert_eq!(
            parse_accelerator("CPU-ONLY"),
            Some(AcceleratorKind::CpuOnly)
        );
        assert_eq!(
            parse_accelerator("\tVulkan\n"),
            Some(AcceleratorKind::Vulkan)
        );
    }

    #[test]
    fn parse_accelerator_unknown_text_is_none() {
        assert_eq!(parse_accelerator("toaster"), None);
        assert_eq!(parse_accelerator(""), None);
        assert_eq!(parse_accelerator("gpugpu"), None);
        assert_eq!(parse_accelerator("cpuonly"), None);
        assert_eq!(parse_accelerator("off"), None);
    }

    #[test]
    fn vram_override_empty_garbage_and_overflow_leave_vram_unchanged() {
        let mut profile = gpu_profile(4_096, 32_000_000_000, None);
        for raw in [
            "",
            "   ",
            "garbage",
            "12abc",
            "-1",
            "18446744073709551616",
            "1e12",
        ] {
            apply_env_overrides(&mut profile, None, Some(raw), None);
            assert_eq!(
                profile.vram_bytes,
                Some(4_096),
                "raw {raw:?} must be ignored"
            );
        }
    }

    #[test]
    fn vram_override_accepts_trimmed_and_boundary_values() {
        let mut profile = gpu_profile(4_096, 32_000_000_000, None);
        apply_env_overrides(&mut profile, None, Some(" 8192 "), None);
        assert_eq!(profile.vram_bytes, Some(8_192));
        // u64::MAX itself parses fine; saturating math downstream is pinned by
        // the active u64-edge test (wave28 H1, landed ahead of this lane).
        let mut maxed = gpu_profile(1, 32_000_000_000, None);
        apply_env_overrides(&mut maxed, None, Some("18446744073709551615"), None);
        assert_eq!(maxed.vram_bytes, Some(u64::MAX));
    }

    #[test]
    fn unified_memory_flag_accepts_only_the_documented_literals() {
        let base = gpu_profile(4_096, 32_000_000_000, None);
        let mut set = base.clone();
        for raw in ["1", "true", "TRUE", "True", " 1 ", " true "] {
            set.unified_memory = false;
            apply_env_overrides(&mut set, None, None, Some(raw));
            assert!(set.unified_memory, "raw {raw:?} must force unified memory");
        }
        let mut clear = base.clone();
        clear.unified_memory = true;
        for raw in ["0", "false", "FALSE", "False", " 0 ", " false "] {
            clear.unified_memory = true;
            apply_env_overrides(&mut clear, None, None, Some(raw));
            assert!(
                !clear.unified_memory,
                "raw {raw:?} must clear unified memory"
            );
        }
        // Garbage leaves the detected flag exactly as it stands.
        let mut untouched = base.clone();
        for raw in ["yes", "no", "", "2", "on", "off", "  "] {
            untouched.unified_memory = true;
            apply_env_overrides(&mut untouched, None, None, Some(raw));
            assert!(untouched.unified_memory, "raw {raw:?} must be ignored");
        }
        let mut other = base;
        other.unified_memory = false;
        apply_env_overrides(&mut other, None, None, Some("garbage"));
        assert!(!other.unified_memory);
    }

    #[test]
    fn overrides_take_precedence_over_detected_profile_values() {
        let mut profile = gpu_profile(4_096, 32_000_000_000, None);
        assert_eq!(profile.accelerator, AcceleratorKind::Cuda);
        assert!(!profile.unified_memory);
        apply_env_overrides(&mut profile, Some("vulkan"), Some("1000000000"), Some("1"));
        assert_eq!(profile.accelerator, AcceleratorKind::Vulkan);
        assert_eq!(profile.vram_bytes, Some(1_000_000_000));
        assert!(profile.unified_memory);
        // CpuOnly and None are only reachable through the override hook.
        let mut forced_cpu = gpu_profile(4_096, 32_000_000_000, None);
        apply_env_overrides(&mut forced_cpu, Some("cpu-only"), None, None);
        assert_eq!(forced_cpu.accelerator, AcceleratorKind::CpuOnly);
        assert_eq!(forced_cpu.vram_bytes, Some(4_096));
    }

    #[test]
    fn unknown_override_text_preserves_every_detected_field() {
        let mut profile = gpu_profile(4_096, 32_000_000_000, None);
        profile.unified_memory = false;
        apply_env_overrides(&mut profile, Some("toaster"), Some("abc"), Some("perhaps"));
        assert_eq!(profile.accelerator, AcceleratorKind::Cuda);
        assert_eq!(profile.vram_bytes, Some(4_096));
        assert!(!profile.unified_memory);
    }

    #[test]
    fn vram_override_of_zero_is_accepted_and_fits_nothing() {
        let mut profile = gpu_profile(4_096, 32_000_000_000, None);
        apply_env_overrides(&mut profile, None, Some("0"), None);
        assert_eq!(profile.vram_bytes, Some(0));
        let report = analyze_fit(&profile, &input(1_000));
        // A zeroed VRAM budget can never admit the GPU path.
        assert_ne!(report.run_mode, RunMode::Gpu);
    }

    #[test]
    fn large_but_safe_model_sizes_saturate_without_panic() {
        // 100 PB: required (~120 PB) stays under the `required * 100` overflow
        // threshold, so this pins the sane upper range end-to-end today.
        let profile = gpu_profile(8_000_000_000, 64_000_000_000, Some(32_000_000_000));
        let report = analyze_fit(&profile, &input(100_000_000_000_000_000));
        assert_eq!(report.required_bytes, 120_000_000_000_000_000);
        assert_eq!(report.fit_level, FitLevel::TooTight);
        assert_eq!(report.run_mode, RunMode::CpuGpu);
    }

    #[test]
    fn huge_model_with_quant_label_recommends_without_overflow() {
        // Exercises the quant step-down multiply (`bytes * bpw`) at a large
        // but safe magnitude: no panic, no bogus recommendation.
        let profile = gpu_profile(8_000_000_000, 64_000_000_000, Some(32_000_000_000));
        let mut model = input(10_000_000_000_000_000); // 10 PB
        model.quantization = Some("Q8_0".to_owned());
        let report = analyze_fit(&profile, &model);
        assert_eq!(report.fit_level, FitLevel::TooTight);
        // Even Q2_K (26/85 of Q8_0) is ~3 PB: no rung can fit 6.8 GiB VRAM.
        assert_eq!(report.recommended_quant, None);
    }

    // The u64-edge saturating pin (max_u64_model_bytes_saturates_without_panic)
    // landed active in wave28 H1 ahead of this lane; F3's ignored duplicate
    // was removed at finalization to avoid a duplicate definition.
}
