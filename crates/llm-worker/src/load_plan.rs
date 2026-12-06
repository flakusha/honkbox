//! Pre-load admission plan for LLM models (`TASK-llm-load-plan-admission`).
//!
//! The plan carries a [`MemoryDemand`] from the catalog's concrete inputs to
//! the ledger BEFORE a model file is loaded. The caller holds the returned
//! [`Lease`] across the load, so a cold load and an inference contend for the
//! same GPU slot. Estimates are deliberately conservative: on-disk bytes are
//! multiplied by 4 to bound dequantized Q4/Q8 weights, and the configured KV
//! ceiling is used as the KV reservation when the KV cache is GPU-resident.

use crate::LlmOptions;
use honkbox_residency::{
    AcquireError, Demand, DemandSource, Lease, Ledger, MemoryDemand, ResourceKind,
};
use std::path::{Path, PathBuf};

/// On-disk-to-dequantized byte factor: Q4 needs ~4x, Q8 ~2x; F16 is
/// over-estimated 4x, which is safe for an upper-bound budget gate.
const DEQUANT_FACTOR: u64 = 4;

fn file_bytes(path: Option<&Path>) -> u64 {
    path.and_then(|path| std::fs::metadata(path).ok())
        .map_or(0, |meta| meta.len().saturating_mul(DEQUANT_FACTOR))
}

/// Concrete, pre-load inputs for one LLM load, with its memory reservation.
#[derive(Debug, Clone)]
pub struct LlmLoadPlan {
    model_path: PathBuf,
    options: LlmOptions,
    /// Header-derived weight quant identity; `None` stays unknown, never guessed.
    quant: Option<String>,
}

impl LlmLoadPlan {
    /// Build a plan from the already-resolved catalog path and cache options.
    #[must_use]
    pub fn new(model_path: impl Into<PathBuf>, options: LlmOptions) -> Self {
        Self {
            model_path: model_path.into(),
            options,
            quant: None,
        }
    }

    /// Attach probed quant identity; absent metadata leaves it unknown.
    #[must_use]
    pub fn with_quant(mut self, quant: Option<&str>) -> Self {
        self.quant = quant.map(str::to_owned);
        self
    }

    /// The probed quant label (e.g. `Q4_K_M`), or `None` when unknown.
    #[must_use]
    pub fn quant(&self) -> Option<&str> {
        self.quant.as_deref()
    }

    /// The conservative memory reservation for this load.
    #[allow(
        clippy::similar_names,
        reason = "paired VRAM/RAM split of one KV budget"
    )]
    #[must_use]
    pub fn memory_demand(&self) -> MemoryDemand {
        let kv = self.options.vram_budget_bytes.unwrap_or(0);
        // ponytail: KV bytes are unknown before the GGUF header is decoded;
        // use the configured KV ceiling for whichever side owns it, and omit
        // it on the other side. Probe *.embedding_length/*.block_count when
        // byte-accurate accounting matters more than this cheap pre-load path.
        let kv_vram = if self.options.offload_kqv { kv } else { 0 };
        let kv_ram = if self.options.offload_kqv { 0 } else { kv };
        MemoryDemand {
            weights_bytes: file_bytes(Some(&self.model_path)),
            projector_bytes: file_bytes(self.options.mmproj_path.as_deref()),
            kv_bytes: kv_vram,
            scratch_bytes: 0,
            ram_bytes: kv_ram,
            headroom_bytes: 0,
            measured: false,
            source: DemandSource::Estimated,
        }
    }

    /// The ledger demand: one GPU slot, held for the whole load.
    #[must_use]
    pub fn demand(&self) -> Demand {
        self.memory_demand().to_demand()
    }

    /// Reserve capacity now; an oversized plan is refused before any load.
    pub fn admit<'a>(&self, ledger: &'a Ledger) -> Result<Lease<'a>, AcquireError> {
        self.admit_as(ledger, ResourceKind::Llm)
    }

    /// Reserve capacity for `kind` now; an oversized plan is refused before any load.
    pub fn admit_as<'a>(
        &self,
        ledger: &'a Ledger,
        kind: ResourceKind,
    ) -> Result<Lease<'a>, AcquireError> {
        ledger.try_acquire_with_demand(kind, self.demand())
    }
}

#[cfg(test)]
#[path = "load_plan/tests.rs"]
mod tests;
