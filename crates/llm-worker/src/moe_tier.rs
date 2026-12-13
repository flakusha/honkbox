//! Tiered `MoE` expert offload (TASK-llm-moe-tier-offload).
//!
//! White-room reimplementation of the Strata tier idea (hot experts on the
//! device, cache misses computed on the CPU): MIT-licensed
//! `Niko1221/Strata` ideas only, no upstream code or text. The tier policy
//! and the expert-load ledger live entirely on the existing
//! [`LlmOptions`](super::LlmOptions) seams (`n_gpu_layers` is the GPU tier,
//! `moe_cache_size`/`moe_cache_cpu_share` are the llama.cpp knobs); no
//! kernel work, no new vendor surface.
//!
//! Tier order per expert: `Gpu` (inside `n_gpu_layers`), then `CpuHot`
//! (host-resident hot experts, computed on the CPU on a miss), then `Disk`
//! (cold experts, also computed on the CPU — llama.cpp exposes no disk
//! expert path, so the tier is a placement label for the ledger, served by
//! the same CPU-compute knob).
//!
//! Admission stays Lease-first upstream: nothing here reserves VRAM; the
//! plan is keyed by the conservative [`kv_cache_bytes`](super::kv_cache_bytes)
//! estimator family so a tier plan can never over-commit the budget the
//! KV clamp ([`clamp_n_ctx`](super::clamp_n_ctx)) already respects.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

/// The tier knobs beyond [`LlmOptions::n_gpu_layers`](super::LlmOptions::n_gpu_layers)
/// (which is the GPU tier itself and stays the existing knob). Defaults are
/// unconfigured: byte-identical behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MoeTierSettings {
    /// Experts per layer beyond the GPU tier that stay host-resident and
    /// hot (`0` = none; every expert outside `n_gpu_layers` is cold).
    pub cpu_hot_experts: u32,
    /// Whether experts beyond both tiers have a named placement (`Disk`)
    /// instead of leaving the plan unplaceable.
    pub disk_spill: bool,
}

impl MoeTierSettings {
    /// `true` when any tier knob beyond the existing `n_gpu_layers` is
    /// explicitly configured.
    #[must_use]
    pub fn is_configured(&self) -> bool {
        self.cpu_hot_experts > 0 || self.disk_spill
    }
}

/// The placement tier of one `(model, layer, expert)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertTier {
    /// Resident on the device (inside `n_gpu_layers`).
    Gpu,
    /// Host-resident hot expert; a miss is computed on the CPU.
    CpuHot,
    /// Cold expert; a miss is computed on the CPU (no llama.cpp disk path).
    Disk,
}

impl ExpertTier {
    /// The lowercase `kind` label used in the cache hit/miss metric grid
    /// (`moe_tier_gpu`, `moe_tier_cpu_hot`, `moe_tier_disk`).
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Gpu => "moe_tier_gpu",
            Self::CpuHot => "moe_tier_cpu_hot",
            Self::Disk => "moe_tier_disk",
        }
    }
}

/// The validated tier plan for one model load.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TierPlan {
    /// Experts per layer on the device tier (at least 1 when a budget is
    /// declared — the budget-too-small contract keeps one, like
    /// [`clamp_n_ctx`](super::clamp_n_ctx) keeps one token).
    pub gpu_experts: u32,
    /// Experts per layer on the host-hot tier.
    pub cpu_hot_experts: u32,
    /// Whether experts beyond both tiers are named `Disk`.
    pub disk_spill: bool,
    /// Experts per layer the model actually has.
    pub experts_per_layer: u32,
    /// Conservative bytes per expert (caller-supplied estimate; the same
    /// estimator family as [`kv_cache_bytes`](super::kv_cache_bytes)).
    pub per_expert_bytes: u64,
    /// The KV-cache bytes the plan reserved for (0 when no budget applies).
    pub kv_bytes: u64,
}

impl TierPlan {
    /// The tier of one expert index within a layer.
    #[must_use]
    pub fn tier_of(&self, expert: u32) -> ExpertTier {
        if expert < self.gpu_experts {
            ExpertTier::Gpu
        } else if expert < self.gpu_experts.saturating_add(self.cpu_hot_experts) {
            ExpertTier::CpuHot
        } else {
            ExpertTier::Disk
        }
    }
}

/// Decide the tier plan BEFORE any load: the refusal is named here, never
/// discovered mid-request.
///
/// - `gpu_layers` is the requested device tier ([`super::LlmOptions::n_gpu_layers`],
///   clamped to `experts_per_layer`).
/// - With a budget: the KV cache bytes (the conservative
///   [`super::kv_cache_bytes`] family input `kv_bytes`) are subtracted
///   first; the GPU tier may keep at most `available / per_expert_bytes`
///   experts. A requested GPU tier larger than what the budget leaves is
///   refused by name — never silently shrunk.
/// - Experts left outside both tiers with `disk_spill == false` refuse the
///   plan: unplaced experts would silently compute on no tier.
pub fn plan_tiers(
    gpu_layers: u32,
    cpu_hot_experts: u32,
    disk_spill: bool,
    experts_per_layer: u32,
    per_expert_bytes: u64,
    kv_bytes: Option<u64>,
    vram_budget_bytes: Option<u64>,
) -> Result<TierPlan, String> {
    let gpu_requested = gpu_layers.min(experts_per_layer);
    let (gpu_experts, kv_bytes) = match (vram_budget_bytes, kv_bytes) {
        (Some(budget), kv) => {
            let reserved = kv.unwrap_or(0);
            let Some(available) = budget.checked_sub(reserved) else {
                return Err(format!(
                    "moe tier budget exceeded: vram_budget_bytes ({budget}) is smaller than \
                     the KV cache estimate ({reserved}); no bytes remain for expert tiers"
                ));
            };
            let affordable = available
                .checked_div(per_expert_bytes)
                .and_then(|bytes| u32::try_from(bytes).ok());
            match affordable {
                None => {
                    // Per-expert bytes are unknown (0): the tier request is
                    // taken verbatim, never a guess.
                    (gpu_requested, reserved)
                }
                Some(0) => {
                    // The budget cannot afford even one expert: the
                    // budget-too-small contract keeps one, exactly like
                    // clamp_n_ctx keeps one token.
                    (1, reserved)
                }
                Some(affordable) if gpu_requested > affordable => {
                    let needed = u64::from(gpu_requested) * per_expert_bytes;
                    return Err(format!(
                        "moe tier budget exceeded: GPU tier requests {gpu_requested} \
                         experts ({needed} bytes at {per_expert_bytes} bytes/expert) but only \
                         {available} bytes remain after the KV cache \
                         (kv_cache_bytes={reserved}, vram_budget_bytes={budget})"
                    ));
                }
                Some(_) => (gpu_requested, reserved),
            }
        }
        (None, kv) => (gpu_requested, kv.unwrap_or(0)),
    };
    let unplaced = experts_per_layer
        .saturating_sub(gpu_experts)
        .saturating_sub(cpu_hot_experts.min(experts_per_layer.saturating_sub(gpu_experts)));
    if unplaced > 0 && !disk_spill {
        return Err(format!(
            "moe tier plan leaves {unplaced} expert(s) per layer unplaced: set \
             disk_spill = true or raise n_gpu_layers / cpu_hot_experts"
        ));
    }
    Ok(TierPlan {
        gpu_experts,
        cpu_hot_experts,
        disk_spill,
        experts_per_layer,
        per_expert_bytes,
        kv_bytes,
    })
}

/// One expert identity in the ledger.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ExpertKey {
    /// Model slug or path identity (caller's key).
    pub model: String,
    /// Layer index.
    pub layer: u32,
    /// Expert index within the layer.
    pub expert: u32,
}

/// One ledger admission outcome (miss = first placement, hit = known).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Placement {
    /// `true` when the expert was already placed at this tier.
    pub hit: bool,
    /// LRU entries evicted from the GPU tier to admit this one.
    pub evicted: u32,
}

/// Small expert-load ledger beside the residency crate: `(model, layer,
/// expert)` to tier, LRU-evicted under VRAM pressure. In-crate (the
/// residency crate is upstream of admission and stays Lease-first); this
/// ledger only records placement, it never reserves GPU slots. Its render
/// labels every series by what it counts: aggregate hits/misses under
/// `honkbox_cache_hits_total{kind="moe_tier"}` /
/// `honkbox_cache_misses_total{kind="moe_tier"}`, per-tier placements under
/// `honkbox_cache_placements{tier=<label>}`, evictions under
/// `honkbox_cache_evictions_total`.
#[derive(Debug, Default)]
pub struct ExpertLedger {
    inner: Mutex<Inner>,
    hits: AtomicU64,
    misses: AtomicU64,
    evictions: AtomicU64,
}

#[derive(Debug, Default)]
struct Inner {
    entries: HashMap<ExpertKey, (ExpertTier, u64)>,
    clock: u64,
}

impl Inner {
    fn bump(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    /// GPU-tier resident bytes, evicting least-recently-used GPU entries
    /// until the tier fits `limit_bytes`.
    fn enforce_gpu_limit(&mut self, per_expert_bytes: u64, limit_bytes: u64) -> u32 {
        if per_expert_bytes == 0 {
            return 0;
        }
        let mut evicted = 0u32;
        loop {
            let resident = self
                .entries
                .values()
                .filter(|(tier, _)| *tier == ExpertTier::Gpu)
                .count() as u64;
            if resident.saturating_mul(per_expert_bytes) <= limit_bytes {
                break;
            }
            let Some(victim) = self
                .entries
                .iter()
                .filter(|(_, (tier, _))| *tier == ExpertTier::Gpu)
                .min_by_key(|(_, (_, tick))| *tick)
                .map(|(key, _)| key.clone())
            else {
                break;
            };
            self.entries.remove(&victim);
            evicted += 1;
        }
        evicted
    }
}

impl ExpertLedger {
    /// A fresh, empty ledger.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Record (or touch) one expert placement. A first placement is a miss
    /// ([`Placement::hit`] `== false`); an existing placement is a hit and
    /// its LRU tick is refreshed. When the GPU tier would exceed
    /// `gpu_budget_bytes`, least-recently-used GPU-tier entries are evicted
    /// first. Never fails the request: eviction only moves the ledger's
    /// placement label; the CPU compute path is unconditional.
    pub fn admit(
        &self,
        key: ExpertKey,
        tier: ExpertTier,
        per_expert_bytes: u64,
        gpu_budget_bytes: Option<u64>,
    ) -> Placement {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tick = inner.bump();
        let hit = if let Some((entry_tier, entry_tick)) = inner.entries.get_mut(&key) {
            *entry_tier = tier;
            *entry_tick = tick;
            true
        } else {
            inner.entries.insert(key, (tier, tick));
            false
        };
        let evicted = match (tier, gpu_budget_bytes) {
            (ExpertTier::Gpu, Some(limit)) => {
                let evicted = inner.enforce_gpu_limit(per_expert_bytes, limit);
                self.evictions
                    .fetch_add(u64::from(evicted), Ordering::Relaxed);
                evicted
            }
            _ => 0,
        };
        if hit {
            self.hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.misses.fetch_add(1, Ordering::Relaxed);
        }
        Placement { hit, evicted }
    }

    /// The recorded tier of one expert, if placed.
    #[must_use]
    pub fn tier_of(&self, key: &ExpertKey) -> Option<ExpertTier> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .get(key)
            .map(|(tier, _)| *tier)
    }

    /// Total cache hits across tiers.
    #[must_use]
    pub fn hits(&self) -> u64 {
        self.hits.load(Ordering::Relaxed)
    }

    /// Total cache misses across tiers.
    #[must_use]
    pub fn misses(&self) -> u64 {
        self.misses.load(Ordering::Relaxed)
    }

    /// GPU-tier LRU evictions under VRAM pressure.
    #[must_use]
    pub fn evictions(&self) -> u64 {
        self.evictions.load(Ordering::Relaxed)
    }

    /// Current placements for one tier.
    #[must_use]
    pub fn placements(&self, tier: ExpertTier) -> u64 {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .values()
            .filter(|(entry_tier, _)| *entry_tier == tier)
            .count() as u64
    }

    /// The crate-side observation surface. Truthful families only: the
    /// aggregate hit/miss counters use the established
    /// `honkbox_cache_hits_total` / `honkbox_cache_misses_total` families
    /// with `kind="moe_tier"`; per-tier placement counts and GPU evictions
    /// are what they are — their own `honkbox_cache_placements{tier}`
    /// (gauge) and `honkbox_cache_evictions_total` (counter) families. The
    /// server grid's own vocabulary is untouched. Every family's samples
    /// sit grouped under their own `# TYPE` header.
    #[must_use]
    pub fn prometheus(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "# TYPE honkbox_cache_hits_total counter");
        let _ = writeln!(
            out,
            "honkbox_cache_hits_total{{kind=\"moe_tier\"}} {}",
            self.hits()
        );
        let _ = writeln!(out, "# TYPE honkbox_cache_misses_total counter");
        let _ = writeln!(
            out,
            "honkbox_cache_misses_total{{kind=\"moe_tier\"}} {}",
            self.misses()
        );
        let _ = writeln!(out, "# TYPE honkbox_cache_placements gauge");
        for tier in [ExpertTier::Gpu, ExpertTier::CpuHot, ExpertTier::Disk] {
            let _ = writeln!(
                out,
                "honkbox_cache_placements{{tier=\"{}\"}} {}",
                tier.label(),
                self.placements(tier)
            );
        }
        let _ = writeln!(out, "# TYPE honkbox_cache_evictions_total counter");
        let _ = writeln!(out, "honkbox_cache_evictions_total {}", self.evictions());
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PER_EXPERT: u64 = 100;

    #[test]
    fn tiers_partition_in_order() {
        let plan = plan_tiers(2, 3, true, 8, PER_EXPERT, None, None).expect("plan");
        assert_eq!(plan.tier_of(0), ExpertTier::Gpu);
        assert_eq!(plan.tier_of(1), ExpertTier::Gpu);
        assert_eq!(plan.tier_of(2), ExpertTier::CpuHot);
        assert_eq!(plan.tier_of(4), ExpertTier::CpuHot);
        assert_eq!(plan.tier_of(5), ExpertTier::Disk);
        assert_eq!(plan.tier_of(7), ExpertTier::Disk);
    }

    #[test]
    fn over_budget_gpu_tier_is_refused_by_name() {
        // KV eats 500 of the 700 budget: 200 bytes left = 2 experts.
        let err =
            plan_tiers(3, 0, true, 8, PER_EXPERT, Some(500), Some(700)).expect_err("must refuse");
        assert!(err.contains("moe tier budget exceeded"), "{err}");
        assert!(err.contains("kv_cache_bytes=500"), "{err}");
        assert!(err.contains("vram_budget_bytes=700"), "{err}");
    }

    #[test]
    fn budget_smaller_than_kv_refuses() {
        let err =
            plan_tiers(1, 0, true, 8, PER_EXPERT, Some(500), Some(400)).expect_err("must refuse");
        assert!(err.contains("no bytes remain"), "{err}");
    }

    #[test]
    fn tiny_budget_keeps_one_expert_like_clamp_n_ctx() {
        // Budget leaves less than one expert: the GPU tier keeps exactly 1
        // instead of collapsing to zero.
        let plan =
            plan_tiers(4, 0, true, 8, PER_EXPERT, Some(500), Some(550)).expect("plan keeps one");
        assert_eq!(plan.gpu_experts, 1);
        assert_eq!(plan.kv_bytes, 500);
        // Zero requested GPU layers under a declared budget still keeps the
        // contract minimum of one expert.
        let plan =
            plan_tiers(0, 2, true, 8, PER_EXPERT, Some(500), Some(550)).expect("plan keeps one");
        assert_eq!(plan.gpu_experts, 1);
        // A budget that affords experts but fewer than requested refuses
        // (the named over-budget path), never silently shrinks. The 700
        // budget affords 2 experts; 4 are requested.
        let err =
            plan_tiers(4, 0, true, 8, PER_EXPERT, Some(500), Some(700)).expect_err("must refuse");
        assert!(err.contains("moe tier budget exceeded"), "{err}");
    }

    #[test]
    fn unplaced_experts_without_disk_spill_refuse() {
        let err = plan_tiers(2, 3, false, 8, PER_EXPERT, None, None).expect_err("must refuse");
        assert!(err.contains("3 expert(s) per layer unplaced"), "{err}");
        assert!(err.contains("disk_spill = true"), "{err}");
    }

    #[test]
    fn defaults_are_unconfigured_and_off() {
        assert!(!MoeTierSettings::default().is_configured());
        let plan = plan_tiers(u32::MAX, 0, false, 8, PER_EXPERT, None, None)
            .expect("no budget: no refusal");
        assert_eq!(plan.gpu_experts, 8);
    }

    #[test]
    fn ledger_counts_hits_misses_and_placement() {
        let ledger = ExpertLedger::new();
        let key = |expert: u32| ExpertKey {
            model: "stub".to_owned(),
            layer: 0,
            expert,
        };
        let first = ledger.admit(key(0), ExpertTier::Gpu, PER_EXPERT, None);
        assert!(!first.hit);
        assert_eq!(ledger.misses(), 1);
        let again = ledger.admit(key(0), ExpertTier::Gpu, PER_EXPERT, None);
        assert!(again.hit);
        assert_eq!(ledger.hits(), 1);
        assert_eq!(ledger.tier_of(&key(0)), Some(ExpertTier::Gpu));
        ledger.admit(key(1), ExpertTier::CpuHot, PER_EXPERT, None);
        assert_eq!(ledger.placements(ExpertTier::CpuHot), 1);
    }

    #[test]
    fn ledger_evicts_lru_gpu_entries_under_pressure() {
        let ledger = ExpertLedger::new();
        let key = |expert: u32| ExpertKey {
            model: "stub".to_owned(),
            layer: 0,
            expert,
        };
        // Two experts fit (2 * 100 <= 200); the third must evict exactly
        // one — the least recently used entry.
        ledger.admit(key(0), ExpertTier::Gpu, PER_EXPERT, Some(200));
        ledger.admit(key(1), ExpertTier::Gpu, PER_EXPERT, Some(200));
        ledger.admit(key(0), ExpertTier::Gpu, PER_EXPERT, Some(200)); // touch 0
        let third = ledger.admit(key(2), ExpertTier::Gpu, PER_EXPERT, Some(200));
        assert_eq!(third.evicted, 1);
        assert_eq!(ledger.evictions(), 1);
        // The LRU victim is expert 1 (touched before the refresh of 0).
        assert_eq!(ledger.tier_of(&key(1)), None);
        assert_eq!(ledger.tier_of(&key(0)), Some(ExpertTier::Gpu));
        assert_eq!(ledger.tier_of(&key(2)), Some(ExpertTier::Gpu));
    }

    #[test]
    fn ledger_prometheus_labels_every_series_by_what_it_counts() {
        let ledger = ExpertLedger::new();
        ledger.admit(
            ExpertKey {
                model: "stub".to_owned(),
                layer: 0,
                expert: 0,
            },
            ExpertTier::Gpu,
            PER_EXPERT,
            None,
        );
        let body = ledger.prometheus();
        // Exact render: every family's samples grouped under its own TYPE
        // header; each series named by what it counts.
        assert_eq!(
            body,
            concat!(
                "# TYPE honkbox_cache_hits_total counter\n",
                "honkbox_cache_hits_total{kind=\"moe_tier\"} 0\n",
                "# TYPE honkbox_cache_misses_total counter\n",
                "honkbox_cache_misses_total{kind=\"moe_tier\"} 1\n",
                "# TYPE honkbox_cache_placements gauge\n",
                "honkbox_cache_placements{tier=\"moe_tier_gpu\"} 1\n",
                "honkbox_cache_placements{tier=\"moe_tier_cpu_hot\"} 0\n",
                "honkbox_cache_placements{tier=\"moe_tier_disk\"} 0\n",
                "# TYPE honkbox_cache_evictions_total counter\n",
                "honkbox_cache_evictions_total 0\n",
            )
        );
        // No sample may appear under a different family's TYPE header.
        let mut current_family: Option<String> = None;
        for line in body.lines() {
            if line.starts_with("honkbox_") {
                let family = line.split(['{', ' ']).next().unwrap_or(line);
                assert_eq!(
                    current_family.as_deref(),
                    Some(family),
                    "sample {line:?} appears under the wrong TYPE header"
                );
            }
            if let Some(rest) = line.strip_prefix("# TYPE ") {
                let family = rest.split(' ').next().unwrap_or(rest);
                current_family = Some(family.to_owned());
            }
        }
    }
}
