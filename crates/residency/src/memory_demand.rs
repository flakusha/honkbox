//! Memory-demand estimator for the LLM seam (TASK-memory-demand-estimator).
//!
//! [`MemoryDemand`] decomposes an inference footprint into the coarse byte
//! buckets operators reason about (weights, projector, KV, scratch, host RAM,
//! headroom) plus a [`DemandSource`] label that always says whether the
//! figures are an estimate, an estimate reduced by the VRAM budget clamp, or
//! a post-load measurement. No per-layer/per-tensor, per-device, or
//! fragmentation detail — the same coarse contract as [`Demand`].
//!
//! Every field is an UPPER BOUND by convention: an unknown or unmeasured
//! component is entered at its conservative estimate, so the VRAM mapping
//! can never understate (the same convention the ledger budget gate uses,
//! where committed bytes bound concurrent admissions). `headroom_bytes` is
//! a device-side margin and counts toward the VRAM total.

use crate::{Demand, ResourceKind};

/// Where the byte figures in a [`MemoryDemand`] came from. Three fixed
/// variants only: no free-form provenance string, no confidence float.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum DemandSource {
    /// Pure estimator output, pre-load.
    #[default]
    Estimated,
    /// Estimator output reduced by the `vram_budget_bytes` clamp.
    Clamped,
    /// Post-load observation (peak RSS/VRAM where available).
    Measured,
}

impl DemandSource {
    /// The readout label: `estimated` / `clamped` / `measured`.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Estimated => "estimated",
            Self::Clamped => "clamped",
            Self::Measured => "measured",
        }
    }

    /// `true` when the byte figures are direct post-load observations.
    #[must_use]
    pub fn is_measured(self) -> bool {
        self == Self::Measured
    }
}

impl std::fmt::Display for DemandSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

/// Coarse inference-memory decomposition with an estimate-vs-measured label.
/// All byte fields are upper bounds (unknown components entered at their
/// conservative estimate), so the [`MemoryDemand::to_demand`] VRAM mapping
/// never understates; `headroom_bytes` counts toward VRAM.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MemoryDemand {
    /// Model weights footprint.
    pub weights_bytes: u64,
    /// Multimodal projector (mmproj) footprint; 0 for text-only models.
    pub projector_bytes: u64,
    /// KV-cache reservation for the planned context.
    pub kv_bytes: u64,
    /// Compute/scratch buffers (sampler, logits, activations). Treated as
    /// `Estimated` until a measurement harness proves otherwise.
    pub scratch_bytes: u64,
    /// Host-RAM component (e.g. K/V kept in system RAM).
    pub ram_bytes: u64,
    /// Device-side safety margin (allocator fragmentation + driver/runtime
    /// overhead), counted toward VRAM — the same concept as the ledger
    /// `Capacities::oom_headroom_bytes`.
    pub headroom_bytes: u64,
    /// `true` when the byte fields above are post-load observations; the
    /// [`DemandSource`] label carries the same fact.
    pub measured: bool,
    /// Estimate vs clamped-estimate vs measurement.
    pub source: DemandSource,
}

impl MemoryDemand {
    /// Conservative VRAM commitment: every device-resident component —
    /// including `headroom_bytes` (allocator fragmentation + driver/runtime
    /// overhead, the same VRAM concept as the ledger
    /// `Capacities::oom_headroom_bytes`) — summed with saturating
    /// arithmetic. Because fields are upper bounds, this never understates
    /// VRAM even when components are unmeasured.
    #[must_use]
    pub fn vram_total_bytes(&self) -> u64 {
        self.weights_bytes
            .saturating_add(self.projector_bytes)
            .saturating_add(self.kv_bytes)
            .saturating_add(self.scratch_bytes)
            .saturating_add(self.headroom_bytes)
    }

    /// Conservative host-RAM commitment (the `ram_bytes` figure alone;
    /// headroom is a device-side margin and counts toward VRAM).
    #[must_use]
    pub fn ram_total_bytes(&self) -> u64 {
        self.ram_bytes
    }

    /// Bytes this plan exceeds `vram_budget_bytes` by (the refusal input
    /// for admission gating, TASK-llm-load-plan-admission). Budget `0` =
    /// unmanaged, always `0`.
    #[must_use]
    pub fn over_budget_bytes(&self, vram_budget_bytes: u64) -> u64 {
        if vram_budget_bytes == 0 {
            0
        } else {
            self.vram_total_bytes().saturating_sub(vram_budget_bytes)
        }
    }

    /// Map onto the ledger's [`Demand`] (total and deterministic): one GPU
    /// slot (the LLM kind holds the shared slot), the conservative VRAM
    /// total, the conservative RAM total, no dedicated CPU threads.
    #[must_use]
    pub fn to_demand(&self) -> Demand {
        Demand {
            gpu_slots: Demand::for_kind(ResourceKind::Llm).gpu_slots,
            vram_bytes: self.vram_total_bytes(),
            ram_bytes: self.ram_total_bytes(),
            cpu_threads: 0,
        }
    }

    /// Map onto a CPU-only [`Demand`] (no GPU slot, no VRAM claim): every
    /// device-resident byte is counted ONCE in host RAM — an offloaded
    /// weight/KV is RAM, never VRAM *and* RAM. Nothing silently reserves a
    /// GPU slot for a CPU stage.
    #[must_use]
    pub fn to_cpu_demand(&self, cpu_threads: u32) -> Demand {
        Demand {
            gpu_slots: Demand::for_kind(ResourceKind::Cpu).gpu_slots,
            vram_bytes: 0,
            ram_bytes: self
                .vram_total_bytes()
                .saturating_add(self.ram_total_bytes()),
            cpu_threads,
        }
    }

    /// Shift offloaded weight and KV bytes out of VRAM and into host RAM so
    /// offloaded bytes are NEVER counted simultaneously in both VRAM and RAM.
    #[must_use]
    pub fn with_offloaded_bytes(mut self, offloaded_weights: u64, offloaded_kv: u64) -> Self {
        let moved_weights = offloaded_weights.min(self.weights_bytes);
        let moved_kv = offloaded_kv.min(self.kv_bytes);
        self.weights_bytes -= moved_weights;
        self.kv_bytes -= moved_kv;
        self.ram_bytes = self
            .ram_bytes
            .saturating_add(moved_weights)
            .saturating_add(moved_kv);
        self
    }

    /// Conservative mapping onto [`Demand`] for a command stage with explicit
    /// slot/thread counts. When `gpu_slots == 0` (CPU-only stages), every
    /// byte lands once in RAM with `vram_bytes == 0`; when `gpu_slots > 0`,
    /// device components land in VRAM and `ram_bytes` lands in RAM without
    /// double-counting.
    #[must_use]
    pub fn to_stage_demand(&self, gpu_slots: u32, cpu_threads: u32) -> Demand {
        if gpu_slots == 0 {
            self.to_cpu_demand(cpu_threads)
        } else {
            Demand {
                gpu_slots,
                vram_bytes: self.vram_total_bytes(),
                ram_bytes: self.ram_total_bytes(),
                cpu_threads,
            }
        }
    }

    /// Mirror of the authoritative context clamp: `clamp_n_ctx` in
    /// llm-worker bounds the planned KV cache by the VRAM budget, so this
    /// helper reduces `kv_bytes` ONLY (saturating at 0) to mirror its byte
    /// effect for labeling. Weights, projector, scratch and headroom cannot
    /// shrink because a budget is smaller — a plan whose non-KV part alone
    /// reaches or exceeds the budget is over budget ([`Self::
    /// over_budget_bytes`] > 0) and must be REFUSED by the caller, not
    /// clamped; this helper removes nothing and leaves the source
    /// unchanged in that case. When bytes were actually removed the source
    /// relabels to [`DemandSource::Clamped`]; a budget already satisfied
    /// leaves the source (and every byte) untouched. `measured` is
    /// PRESERVED — it records that the underlying figures were observed
    /// post-load, while the clamp is an admission-side reduction; the
    /// readout label still says `clamped` so the reduction is never hidden.
    /// Budget `0` = unmanaged: returned unchanged.
    #[must_use]
    pub fn clamped_to_budget(mut self, vram_budget_bytes: u64) -> Self {
        if vram_budget_bytes > 0 {
            let non_kv = self.vram_total_bytes() - self.kv_bytes;
            if non_kv < vram_budget_bytes {
                let over = self.over_budget_bytes(vram_budget_bytes);
                let take = over.min(self.kv_bytes);
                if take > 0 {
                    self.kv_bytes -= take;
                    self.source = DemandSource::Clamped;
                }
            }
        }
        self
    }
}

/// One-line readout carrying the estimate-vs-measured label.
impl std::fmt::Display for MemoryDemand {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "memory demand ({}): weights {} B, projector {} B, kv {} B, scratch {} B, headroom {} B, ram {} B, vram total {} B (incl. headroom)",
            self.source.label(),
            self.weights_bytes,
            self.projector_bytes,
            self.kv_bytes,
            self.scratch_bytes,
            self.headroom_bytes,
            self.ram_total_bytes(),
            self.vram_total_bytes(),
        )
    }
}

#[cfg(test)]
mod demand_admission_tests {
    use super::*;
    use crate::{Committed, Ledger, LedgerConfig, PollOutcome};

    fn cpu_demand(threads: u32) -> Demand {
        MemoryDemand {
            weights_bytes: 100,
            kv_bytes: 20,
            ram_bytes: 40,
            headroom_bytes: 8,
            ..MemoryDemand::default()
        }
        .to_cpu_demand(threads)
    }

    #[test]
    fn demand_admission_cpu_never_takes_a_gpu_slot() {
        let ledger = Ledger::new();
        let gpu = ledger.try_acquire(ResourceKind::Sd).expect("gpu held");
        let demand = cpu_demand(2);
        assert_eq!(demand.gpu_slots, 0);
        assert_eq!(demand.vram_bytes, 0);
        assert_eq!(demand.ram_bytes, 168);
        let lease = ledger
            .try_acquire_with_demand(ResourceKind::Cpu, demand)
            .expect("cpu fits while the gpu slot is held");
        let snapshot = ledger.resource_snapshot();
        assert_eq!(snapshot.committed.gpu_slots, 1, "only sd holds a slot");
        assert_eq!(snapshot.committed.ram_bytes, 168);
        drop(lease);
        assert_eq!(ledger.resource_snapshot().committed.ram_bytes, 0);
        drop(gpu);
    }

    #[test]
    fn demand_admission_offloaded_bytes_are_never_double_counted() {
        let base = MemoryDemand {
            weights_bytes: 1_000,
            projector_bytes: 200,
            kv_bytes: 500,
            scratch_bytes: 100,
            ram_bytes: 50,
            headroom_bytes: 150,
            measured: false,
            source: DemandSource::Estimated,
        };
        let total_before = base.vram_total_bytes() + base.ram_total_bytes();
        let offloaded = base.with_offloaded_bytes(400, 200);
        let demand = offloaded.to_stage_demand(1, 2);
        assert_eq!(demand.gpu_slots, 1);
        assert_eq!(demand.cpu_threads, 2);
        assert_eq!(demand.vram_bytes, 1_350);
        assert_eq!(demand.ram_bytes, 650);
        assert_eq!(
            demand.vram_bytes + demand.ram_bytes,
            total_before,
            "offloaded weights/KV must move from VRAM to RAM without double-counting"
        );
    }

    #[test]
    fn demand_admission_queued_demand_survives_default_reconfiguration() {
        let mut config = LedgerConfig::new();
        config.capacities.cpu_threads = 4;
        config.capacities.ram_bytes = 1_000;
        let ledger = Ledger::with_config(config.clone());
        let held = ledger
            .try_acquire_with_demand(
                ResourceKind::Cpu,
                Demand {
                    gpu_slots: 0,
                    vram_bytes: 0,
                    ram_bytes: 700,
                    cpu_threads: 2,
                },
            )
            .expect("first cpu lease");
        let exact = Demand {
            gpu_slots: 0,
            vram_bytes: 0,
            ram_bytes: 600,
            cpu_threads: 3,
        };
        let ticket = ledger
            .enqueue_with_demand(ResourceKind::Cpu, exact)
            .expect("queued exact demand");
        // Reconfigure static kind defaults while waiter is queued: must NOT
        // overwrite the validated demand carried by `ticket`.
        config.kind_mut(ResourceKind::Cpu).demand = Demand {
            gpu_slots: 0,
            vram_bytes: 0,
            ram_bytes: 10,
            cpu_threads: 1,
        };
        ledger.configure(config);
        drop(held);
        match ticket.poll() {
            PollOutcome::Granted(lease) => {
                let snap = ledger.resource_snapshot();
                assert_eq!(snap.committed.ram_bytes, 600);
                assert_eq!(snap.committed.cpu_threads, 3);
                drop(lease);
            }
            other => panic!("expected grant, got {other:?}"),
        }
        assert_eq!(ledger.resource_snapshot().committed, Committed::default());
    }

    #[test]
    fn demand_admission_never_fitting_demand_is_rejected_without_a_lease() {
        let mut config = LedgerConfig::new();
        config.capacities.cpu_threads = 2;
        let ledger = Ledger::with_config(config);
        let demand = Demand {
            cpu_threads: 3,
            ..Demand::for_kind(ResourceKind::Cpu)
        };
        assert_eq!(
            ledger
                .try_acquire_with_demand(ResourceKind::Cpu, demand)
                .unwrap_err(),
            crate::AcquireError::Oversized {
                what: "cpu threads"
            }
        );
        assert_eq!(
            ledger
                .enqueue_with_demand(ResourceKind::Cpu, demand)
                .unwrap_err(),
            crate::EnqueueError::Oversized {
                what: "cpu threads"
            }
        );
        let stats = ledger.stats(ResourceKind::Cpu);
        assert_eq!(stats.rejections_capacity, 2);
        assert_eq!(stats.running, 0);
        assert_eq!(stats.queue_depth, 0);
        assert_eq!(ledger.resource_snapshot().committed, Committed::default());
    }

    #[test]
    fn demand_admission_queued_waiter_keeps_exact_demand_and_releases_it() {
        let mut config = LedgerConfig::new();
        config.capacities.cpu_threads = 2;
        let ledger = Ledger::with_config(config);
        let base = Demand {
            cpu_threads: 1,
            ..Demand::for_kind(ResourceKind::Cpu)
        };
        let held = ledger
            .try_acquire_with_demand(ResourceKind::Cpu, base)
            .expect("first cpu lease");
        let queued = Demand {
            cpu_threads: 2,
            ram_bytes: 64,
            ..Demand::for_kind(ResourceKind::Cpu)
        };
        let ticket = ledger
            .enqueue_with_demand(ResourceKind::Cpu, queued)
            .expect("queued");
        assert!(matches!(ticket.poll(), PollOutcome::Waiting));
        drop(held);
        match ticket.poll() {
            PollOutcome::Granted(lease) => {
                let snapshot = ledger.resource_snapshot();
                assert_eq!(snapshot.committed.cpu_threads, 2);
                assert_eq!(snapshot.committed.ram_bytes, 64);
                drop(lease);
            }
            other => panic!("expected grant, got {other:?}"),
        }
        assert_eq!(ledger.resource_snapshot().committed, Committed::default());
    }
}

#[cfg(test)]
#[path = "memory_demand/tests.rs"]
mod tests;
