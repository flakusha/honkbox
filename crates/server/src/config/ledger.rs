use std::collections::BTreeMap;
use std::time::Duration;

use honkbox_residency::ResourceKind;

use super::file::FileLedger;

/// Default `[ledger] queue_cap` (TASK-resource-ledger-bounded-queue): ONE
/// waiter per kind — the REQ-6 depth-1 admission policy, per kind. `0` is
/// clamped to `1` (a zero queue would reject every busy request as
/// `queue_full` before the TTL ever runs).
pub const DEFAULT_LEDGER_QUEUE_CAP: usize = 1;

/// Resolved `[ledger]` knobs: the resource ledger's capacity budgets and
/// bounded admission-queue settings. Defaults keep the single-tenant dev
/// flow unchanged (one GPU slot, unmanaged byte/thread budgets, depth-1
/// queues); the per-kind maps refine specific kinds only.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LedgerSettings {
    /// GPU slot count (`gpu_slots`, env `HONKBOX_LEDGER_GPU_SLOTS`).
    pub gpu_slots: u32,
    /// VRAM budget in bytes (`vram_budget_bytes`, env
    /// `HONKBOX_LEDGER_VRAM_BUDGET`); `0` = unmanaged.
    pub vram_budget_bytes: u64,
    /// RAM budget in bytes (`ram_budget_bytes`, env
    /// `HONKBOX_LEDGER_RAM_BUDGET`); `0` = unmanaged.
    pub ram_budget_bytes: u64,
    /// CPU thread budget (`cpu_threads`, env `HONKBOX_LEDGER_CPU_THREADS`);
    /// `0` = unmanaged.
    pub cpu_threads: u64,
    /// OOM near-miss pressure margin in bytes (`oom_headroom_bytes`, env
    /// `HONKBOX_LEDGER_OOM_HEADROOM`); `0` = metric fires only at exact
    /// budget fill.
    pub oom_headroom_bytes: u64,
    /// Queue length per kind (`queue_cap`, env `HONKBOX_LEDGER_QUEUE_CAP`,
    /// clamped to >= 1); overridden per kind by `queue_caps`.
    pub queue_cap: usize,
    /// Per-kind queue-cap overrides (`[ledger.queue_caps]`, file-only).
    pub queue_caps: Vec<(ResourceKind, usize)>,
    /// Per-kind VRAM demand estimates in bytes (`[ledger.vram_demand]`,
    /// file-only); `0` (the default) = the kind claims no VRAM.
    pub vram_demand: Vec<(ResourceKind, u64)>,
}

impl Default for LedgerSettings {
    fn default() -> Self {
        Self {
            gpu_slots: 1,
            vram_budget_bytes: 0,
            ram_budget_bytes: 0,
            cpu_threads: 0,
            oom_headroom_bytes: 0,
            queue_cap: DEFAULT_LEDGER_QUEUE_CAP,
            queue_caps: Vec::new(),
            vram_demand: Vec::new(),
        }
    }
}

/// Resolve the `[ledger]` knobs: defaults → file keys → env overrides (the
/// scalar knobs only; the per-kind maps are file-only per the house
/// pattern). Invalid env values keep the previous stage, matching the
/// GC/swap knobs; unknown kind labels in the maps are config errors (a
/// silently ignored typo would admit far more than the operator wrote).
/// Pure (env as args) so tests stay thread-safe.
#[allow(clippy::too_many_arguments)]
pub(super) fn ledger_settings(
    file: &FileLedger,
    gpu_slots_env: Option<&str>,
    vram_env: Option<&str>,
    ram_env: Option<&str>,
    cpu_env: Option<&str>,
    headroom_env: Option<&str>,
    queue_cap_env: Option<&str>,
) -> Result<LedgerSettings, String> {
    let mut cfg = LedgerSettings::default();
    if let Some(v) = file.gpu_slots {
        // A zero-slot ledger rejects every GPU demand forever; clamp like
        // queue_cap instead of blaming the request.
        cfg.gpu_slots = v.max(1);
    }
    if let Some(v) = file.vram_budget_bytes {
        cfg.vram_budget_bytes = v;
    }
    if let Some(v) = file.ram_budget_bytes {
        cfg.ram_budget_bytes = v;
    }
    if let Some(v) = file.cpu_threads {
        cfg.cpu_threads = v;
    }
    if let Some(v) = file.oom_headroom_bytes {
        cfg.oom_headroom_bytes = v;
    }
    if let Some(v) = file.queue_cap {
        cfg.queue_cap = v.max(1);
    }
    if let Some(v) = gpu_slots_env
        && !v.is_empty()
        && let Ok(parsed) = v.parse::<u32>()
    {
        cfg.gpu_slots = parsed.max(1);
    }
    if let Some(v) = vram_env
        && !v.is_empty()
        && let Ok(parsed) = v.parse::<u64>()
    {
        cfg.vram_budget_bytes = parsed;
    }
    if let Some(v) = ram_env
        && !v.is_empty()
        && let Ok(parsed) = v.parse::<u64>()
    {
        cfg.ram_budget_bytes = parsed;
    }
    if let Some(v) = cpu_env
        && !v.is_empty()
        && let Ok(parsed) = v.parse::<u64>()
    {
        cfg.cpu_threads = parsed;
    }
    if let Some(v) = headroom_env
        && !v.is_empty()
        && let Ok(parsed) = v.parse::<u64>()
    {
        cfg.oom_headroom_bytes = parsed;
    }
    if let Some(v) = queue_cap_env
        && !v.is_empty()
        && let Ok(parsed) = v.parse::<usize>()
    {
        cfg.queue_cap = parsed.max(1);
    }
    cfg.queue_caps = kind_overrides(file.queue_caps.as_ref(), "queue_caps")?;
    cfg.vram_demand = kind_overrides(file.vram_demand.as_ref(), "vram_demand")?;
    Ok(cfg)
}

/// Parse one file-only `[ledger.<map>]` kind table into validated
/// `(ResourceKind, value)` pairs; an unknown label is a config error.
pub(super) fn kind_overrides<T: Copy>(
    map: Option<&BTreeMap<String, T>>,
    section: &str,
) -> Result<Vec<(ResourceKind, T)>, String> {
    let Some(map) = map else {
        return Ok(Vec::new());
    };
    map.iter()
        .map(|(label, value)| {
            let kind = ResourceKind::from_label(label).ok_or_else(|| {
                format!(
                    "[ledger] {section}: unknown kind {label:?} (expected one of \
                     sd, llm, ocr, embed, rag, comfy, blender, 3d, training)"
                )
            })?;
            Ok((kind, *value))
        })
        .collect()
}

/// Build the residency ledger configuration from the resolved settings plus
/// the queue TTL (`[server] queue_wait_secs`): the ledger's eviction clock
/// and the admission 429's "gave up waiting after Xs" share one knob, so
/// they can never disagree.
pub fn residency_config(
    settings: &LedgerSettings,
    queue_ttl: Duration,
) -> honkbox_residency::LedgerConfig {
    let mut config = honkbox_residency::LedgerConfig::new();
    config.capacities.gpu_slots = settings.gpu_slots;
    config.capacities.vram_bytes = settings.vram_budget_bytes;
    config.capacities.ram_bytes = settings.ram_budget_bytes;
    config.capacities.cpu_threads = settings.cpu_threads;
    config.capacities.oom_headroom_bytes = settings.oom_headroom_bytes;
    for kind in ResourceKind::ALL {
        let kind_settings = config.kind_mut(kind);
        kind_settings.ttl = queue_ttl;
        kind_settings.queue_cap = settings
            .queue_caps
            .iter()
            .find(|(k, _)| *k == kind)
            .map_or(settings.queue_cap, |(_, cap)| *cap)
            .max(1);
        if let Some((_, vram)) = settings.vram_demand.iter().find(|(k, _)| *k == kind) {
            kind_settings.demand.vram_bytes = *vram;
        }
    }
    config
}
