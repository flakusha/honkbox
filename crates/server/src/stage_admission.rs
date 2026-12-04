//! Immutable block resource profiles and demand-bearing stage admission
//! (`TASK-command-stage-admission`).
//!
//! Consumes [`honkbox_residency::MemoryDemand`] directly — no rival memory
//! struct — and coordinates with [`crate::jobs::AdmissionOutcome`] and
//! [`crate::jobs::JobPhase`]. Every stage resolves an immutable
//! [`BlockResourceProfile`] and acquires demand-bearing capacity BEFORE any
//! model load, heavyweight allocation, or external process spawn.
// size-allow: 500

use std::fmt::{self, Write as _};
use std::time::{Duration, Instant};

use honkbox_residency::{
    AcquireError, Demand, DemandSource, EnqueueError, Lease, Ledger, MemoryDemand, PollOutcome,
    ResourceKind,
};
use serde_json::json;
use sha2::{Digest, Sha256};

use crate::jobs::{AdmissionOutcome, JobPhase};

/// Baseline conservative SD workspace estimate (64 MiB weights/activations floor
/// plus 32 MiB device headroom; explicitly `Estimated`, never `Measured`).
const SD_BASE_SCRATCH_BYTES: u64 = 64 * 1024 * 1024;
const SD_HEADROOM_BYTES: u64 = 32 * 1024 * 1024;
/// Bounded CPU working-set floor for raster image ops (4 MiB).
const CPU_MIN_WORKING_BYTES: u64 = 4 * 1024 * 1024;

/// Immutable resource profile resolved for one command stage before admission.
/// References [`MemoryDemand`] directly rather than defining a second schema.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BlockResourceProfile {
    /// Profile id declared on the block descriptor (e.g. `sd.gpu.v1`, `image.cpu.v1`).
    pub(crate) id: String,
    /// Schema version of this resource profile.
    pub(crate) version: u32,
    /// Admission resource kind (`Sd`, `Cpu`, `Comfy`, etc.).
    pub(crate) resource_kind: ResourceKind,
    /// Eight-field memory decomposition from `honkbox-residency`.
    pub(crate) memory: MemoryDemand,
    /// GPU slots required (`0` for CPU-only stages and reused managed permits).
    pub(crate) gpu_slots: u32,
    /// CPU worker threads required.
    pub(crate) cpu_threads: u32,
    /// Conservative duration estimate in milliseconds.
    pub(crate) estimated_duration_ms: u64,
    /// Whether this stage requires exclusive box ownership.
    pub(crate) exclusive: bool,
    /// Managed `ComfyUI` lifetime-lease rule: reuse the managed process permit
    /// instead of double-acquiring `ResourceKind::Comfy`.
    pub(crate) reuse_managed_permit: bool,
    /// Canonical lowercase 64-hex SHA-256 digest of this immutable profile.
    pub(crate) sha256: String,
}

impl BlockResourceProfile {
    /// Build a profile and stamp its canonical SHA-256 digest.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        id: impl Into<String>,
        version: u32,
        resource_kind: ResourceKind,
        memory: MemoryDemand,
        gpu_slots: u32,
        cpu_threads: u32,
        estimated_duration_ms: u64,
        exclusive: bool,
        reuse_managed_permit: bool,
    ) -> Self {
        let id = id.into();
        let digest = profile_digest(
            &id,
            version,
            resource_kind,
            memory,
            gpu_slots,
            cpu_threads,
            estimated_duration_ms,
            exclusive,
            reuse_managed_permit,
        );
        Self {
            id,
            version,
            resource_kind,
            memory,
            gpu_slots,
            cpu_threads,
            estimated_duration_ms,
            exclusive,
            reuse_managed_permit,
            sha256: digest,
        }
    }

    /// Conservative [`Demand`] derived from [`MemoryDemand`] without
    /// double-counting offloaded bytes. Reused managed permits carry zero
    /// additional ledger demand.
    #[must_use]
    pub(crate) fn demand(&self) -> Demand {
        if self.reuse_managed_permit {
            Demand::default()
        } else {
            self.memory
                .to_stage_demand(self.gpu_slots, self.cpu_threads)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn profile_digest(
    id: &str,
    version: u32,
    resource_kind: ResourceKind,
    memory: MemoryDemand,
    gpu_slots: u32,
    cpu_threads: u32,
    estimated_duration_ms: u64,
    exclusive: bool,
    reuse_managed_permit: bool,
) -> String {
    let doc = json!({
        "id": id,
        "version": version,
        "resource_kind": resource_kind.label(),
        "memory": {
            "weights_bytes": memory.weights_bytes,
            "projector_bytes": memory.projector_bytes,
            "kv_bytes": memory.kv_bytes,
            "scratch_bytes": memory.scratch_bytes,
            "ram_bytes": memory.ram_bytes,
            "headroom_bytes": memory.headroom_bytes,
            "measured": memory.measured,
            "source": memory.source.label(),
        },
        "gpu_slots": gpu_slots,
        "cpu_threads": cpu_threads,
        "estimated_duration_ms": estimated_duration_ms,
        "exclusive": exclusive,
        "reuse_managed_permit": reuse_managed_permit,
    });
    let canonical = crate::routes::command_blocks::canonical(&doc);
    let bytes = serde_json::to_vec(&canonical).unwrap_or_default();
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        write!(&mut out, "{byte:02x}").expect("write hex digest");
    }
    out
}

/// Hand-rolled admission error carrying the exact [`AdmissionOutcome`] and
/// HTTP status (`503` for never-fitting/unknown profile, `429` for busy/queue).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum StageAdmissionError {
    UnknownProfile(String),
    Rejected {
        outcome: AdmissionOutcome,
        status: u16,
        detail: String,
    },
}

impl StageAdmissionError {
    #[allow(dead_code)] // asserted by protocol tests
    #[must_use]
    pub(crate) fn status(&self) -> u16 {
        match self {
            Self::UnknownProfile(_) => 503,
            Self::Rejected { status, .. } => *status,
        }
    }

    #[allow(dead_code)] // asserted by protocol tests
    #[must_use]
    pub(crate) fn outcome(&self) -> AdmissionOutcome {
        match self {
            Self::UnknownProfile(_) => AdmissionOutcome::RejectedOversized,
            Self::Rejected { outcome, .. } => *outcome,
        }
    }
}

impl fmt::Display for StageAdmissionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownProfile(id) => write!(f, "unknown stage resource profile {id:?}"),
            Self::Rejected { detail, .. } => f.write_str(detail),
        }
    }
}

impl std::error::Error for StageAdmissionError {}

/// Resolve the immutable [`BlockResourceProfile`] for a P0 image stage (or
/// managed `ComfyUI` permit reuse). All figures are conservative estimates
/// (`DemandSource::Estimated`, `measured: false`).
pub(crate) fn resolve_stage_profile(
    profile_id: &str,
    width: u32,
    height: u32,
) -> Result<BlockResourceProfile, StageAdmissionError> {
    let pixels = u64::from(width.max(1)).saturating_mul(u64::from(height.max(1)));
    let rgba_bytes = pixels.saturating_mul(4);
    match profile_id {
        "sd.gpu.v1" => {
            let scratch_bytes = SD_BASE_SCRATCH_BYTES.saturating_add(rgba_bytes.saturating_mul(8));
            let memory = MemoryDemand {
                weights_bytes: 0,
                projector_bytes: 0,
                kv_bytes: 0,
                scratch_bytes,
                ram_bytes: rgba_bytes.saturating_mul(2),
                headroom_bytes: SD_HEADROOM_BYTES,
                measured: false,
                source: DemandSource::Estimated,
            };
            Ok(BlockResourceProfile::new(
                "sd.gpu.v1",
                1,
                ResourceKind::Sd,
                memory,
                1,
                1,
                5_000,
                false,
                false,
            ))
        }
        "image.cpu.v1" => {
            let ram_bytes = CPU_MIN_WORKING_BYTES.max(rgba_bytes.saturating_mul(3));
            let memory = MemoryDemand {
                weights_bytes: 0,
                projector_bytes: 0,
                kv_bytes: 0,
                scratch_bytes: 0,
                ram_bytes,
                headroom_bytes: 0,
                measured: false,
                source: DemandSource::Estimated,
            };
            Ok(BlockResourceProfile::new(
                "image.cpu.v1",
                1,
                ResourceKind::Cpu,
                memory,
                0,
                1,
                500,
                false,
                false,
            ))
        }
        "comfy.managed.v1" => {
            // Managed ComfyUI already holds its lifetime `ResourceKind::Comfy`
            // lease; stages reuse the process permit and never double-acquire.
            Ok(BlockResourceProfile::new(
                "comfy.managed.v1",
                1,
                ResourceKind::Comfy,
                MemoryDemand::default(),
                0,
                0,
                10_000,
                false,
                true,
            ))
        }
        other => Err(StageAdmissionError::UnknownProfile(other.to_owned())),
    }
}

/// RAII stage lease holding the exact demand granted by the ledger (or a
/// managed-runtime permit token with no duplicate lease).
#[derive(Debug)]
pub(crate) struct StageLease<'a> {
    _lease: Option<Lease<'a>>,
    profile: BlockResourceProfile,
    demand: Demand,
    outcome: AdmissionOutcome,
}

/// Durable admission/release audit recorded on a stage after execution settles.
#[allow(dead_code)] // read by stage admission tests and stage records
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StageReleaseRecord {
    pub(crate) profile_sha256: String,
    pub(crate) demand: Demand,
    pub(crate) outcome: AdmissionOutcome,
    pub(crate) phase: JobPhase,
    pub(crate) release_reason: &'static str,
}

impl StageLease<'_> {
    #[allow(dead_code)]
    pub(crate) fn profile(&self) -> &BlockResourceProfile {
        &self.profile
    }

    #[allow(dead_code)]
    pub(crate) fn demand(&self) -> Demand {
        self.demand
    }

    #[allow(dead_code)]
    pub(crate) fn outcome(&self) -> AdmissionOutcome {
        self.outcome
    }

    /// Release the held lease explicitly with a named reason (`completed`,
    /// `failed`, `cancelled`, `timeout`). Dropping without calling this method
    /// still releases the exact committed demand via [`Lease::drop`].
    #[allow(dead_code)]
    pub(crate) fn finish_with(
        self,
        phase: JobPhase,
        release_reason: &'static str,
    ) -> StageReleaseRecord {
        let record = StageReleaseRecord {
            profile_sha256: self.profile.sha256.clone(),
            demand: self.demand,
            outcome: self.outcome,
            phase,
            release_reason,
        };
        drop(self);
        record
    }
}

/// Admit one stage against a test-local or process-global [`Ledger`] using its
/// resolved [`BlockResourceProfile`]. Never-fitting demand returns 503 before
/// any work starts; transient busy demand respects `wait` and returns 429 on
/// queue full or timeout.
#[allow(dead_code, clippy::too_many_lines)] // exercised by command_stage_admission protocol tests
pub(crate) fn admit_stage(
    ledger: &Ledger,
    profile: BlockResourceProfile,
    wait: Duration,
) -> Result<StageLease<'_>, StageAdmissionError> {
    if profile.reuse_managed_permit {
        return Ok(StageLease {
            _lease: None,
            demand: Demand::default(),
            profile,
            outcome: AdmissionOutcome::AcquiredFast,
        });
    }
    let demand = profile.demand();
    match ledger.try_acquire_with_demand(profile.resource_kind, demand) {
        Ok(lease) => {
            return Ok(StageLease {
                _lease: Some(lease),
                profile,
                demand,
                outcome: AdmissionOutcome::AcquiredFast,
            });
        }
        Err(AcquireError::Oversized { what }) => {
            let outcome = AdmissionOutcome::RejectedOversized;
            return Err(StageAdmissionError::Rejected {
                outcome,
                status: outcome.status().unwrap_or(503),
                detail: format!(
                    "stage profile {} ({}) exceeds configured capacity ({what})",
                    profile.id, profile.resource_kind
                ),
            });
        }
        Err(AcquireError::Busy) => {}
    }
    if wait.is_zero() {
        let outcome = AdmissionOutcome::RejectedNoWait;
        return Err(StageAdmissionError::Rejected {
            outcome,
            status: outcome.status().unwrap_or(429),
            detail: format!(
                "resource kind {} busy; queueing disabled",
                profile.resource_kind
            ),
        });
    }
    let ticket = match ledger.enqueue_with_demand(profile.resource_kind, demand) {
        Ok(ticket) => ticket,
        Err(EnqueueError::Oversized { what }) => {
            let outcome = AdmissionOutcome::RejectedOversized;
            return Err(StageAdmissionError::Rejected {
                outcome,
                status: outcome.status().unwrap_or(503),
                detail: format!(
                    "stage profile {} ({}) exceeds configured capacity ({what})",
                    profile.id, profile.resource_kind
                ),
            });
        }
        Err(EnqueueError::QueueFull { .. }) => {
            let outcome = AdmissionOutcome::RejectedQueueFull;
            return Err(StageAdmissionError::Rejected {
                outcome,
                status: outcome.status().unwrap_or(429),
                detail: format!("resource kind {} queue is full", profile.resource_kind),
            });
        }
    };
    let deadline = Instant::now() + wait;
    loop {
        match ticket.poll() {
            PollOutcome::Granted(lease) => {
                return Ok(StageLease {
                    _lease: Some(lease),
                    profile,
                    demand,
                    outcome: AdmissionOutcome::AcquiredAfterQueue,
                });
            }
            PollOutcome::Expired => {
                let outcome = AdmissionOutcome::RejectedTimeout;
                return Err(StageAdmissionError::Rejected {
                    outcome,
                    status: outcome.status().unwrap_or(429),
                    detail: format!("stage admission timed out for {}", profile.resource_kind),
                });
            }
            PollOutcome::Cancelled => {
                let outcome = AdmissionOutcome::CancelledQueued;
                return Err(StageAdmissionError::Rejected {
                    outcome,
                    status: outcome.status().unwrap_or(429),
                    detail: format!("queued stage cancelled for {}", profile.resource_kind),
                });
            }
            PollOutcome::Waiting => {}
        }
        if Instant::now() >= deadline {
            let _ = ticket.cancel();
            let outcome = AdmissionOutcome::RejectedTimeout;
            return Err(StageAdmissionError::Rejected {
                outcome,
                status: outcome.status().unwrap_or(429),
                detail: format!("stage admission timed out for {}", profile.resource_kind),
            });
        }
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// Structural admit-before-load gate: acquires demand-bearing capacity FIRST,
/// invokes `work` ONLY after the lease is held, and guarantees RAII release
/// across success, error, cancel, timeout, and panic/drop paths.
#[allow(dead_code)] // exercised by command_stage_admission protocol tests
pub(crate) fn run_admitted_stage<T, E, F>(
    ledger: &Ledger,
    profile: BlockResourceProfile,
    wait: Duration,
    work: F,
) -> Result<(T, StageReleaseRecord), Result<StageAdmissionError, (E, StageReleaseRecord)>>
where
    F: FnOnce(&StageLease<'_>) -> Result<T, E>,
{
    let lease = admit_stage(ledger, profile, wait).map_err(Ok)?;
    match work(&lease) {
        Ok(value) => {
            let record = lease.finish_with(JobPhase::Finished, "completed");
            Ok((value, record))
        }
        Err(err) => {
            let record = lease.finish_with(JobPhase::Finished, "failed");
            Err(Err((err, record)))
        }
    }
}
