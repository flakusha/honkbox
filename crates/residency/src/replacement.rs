//! Per-host replacement VRAM arithmetic
//! (TASK-residency-vram-exclude-incoming) and the host/model tagging those
//! leases need.
//!
//! A same-slot replacement re-loads a model the incoming host already
//! holds: the host's own committed VRAM is not "another resident", so it
//! must be excluded from the budget check — otherwise a replacement whose
//! incoming model is the sole resident can never be admitted (the old
//! demand and the new demand are briefly summed, which always looks like
//! an over-commit). The rule is narrow and honest:
//!
//! - `other_residents = total_committed - incoming_host_committed`,
//!   floored at zero ([`effective_other_vram`]);
//! - admitted iff `other_residents + incoming.vram_bytes <= budget`
//!   (or the budget is unmanaged);
//! - a genuinely full budget still rejects — exclusion never turns a real
//!   over-commit into an admission.
//!
//! All math is admission-time estimates under the ledger lock; the
//! [`ReplacementDiagnostic`] is a local diagnostics/tracing value only —
//! no public response field or capability flag is introduced here.

use super::{AcquireError, Demand, DeviceDemand, Ledger, ResourceKind, lock};

/// Optional host/model tagging for a replacement lease: which host the
/// incoming demand belongs to (its own committed VRAM is excluded from the
/// replacement's budget check) and, optionally, which model it is.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LeaseSubject {
    /// The host the incoming demand belongs to (`None` = un-tagged; the
    /// lease behaves exactly like a plain lease).
    pub host_id: Option<String>,
    /// The model the incoming demand loads (`None` = no model tag).
    pub model_slug: Option<String>,
}

/// The "other residents" VRAM sum for a same-slot replacement: the
/// incoming host's own committed bytes are excluded and the remainder is
/// floored at zero (an underflow must never panic the ledger or produce a
/// phantom admission margin).
#[must_use]
pub fn effective_other_vram(total_committed: u64, incoming_host_committed: u64) -> u64 {
    total_committed.saturating_sub(incoming_host_committed)
}

/// Local diagnostics for one replacement decision (admitted or rejected):
/// a tracing/logging value only — never a public response field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplacementDiagnostic {
    /// The incoming host (`None` = un-tagged replacement).
    pub incoming_host: Option<String>,
    /// The replacement's own VRAM demand (admission-time estimate).
    pub incoming_demand_bytes: u64,
    /// The incoming host's own committed VRAM, excluded from the check.
    pub excluded_host_bytes: u64,
    /// VRAM committed by everyone else (`total - excluded`, floored 0).
    pub other_residents_bytes: u64,
    /// The managed VRAM budget (`0` = unmanaged, never a rejection).
    pub budget_bytes: u64,
    /// Whether the replacement passes the budget check under these values.
    pub admitted: bool,
}

impl ReplacementDiagnostic {
    /// Compute the diagnostic for one replacement decision. Pure: the
    /// ledger passes its locked state in, tests pass synthetic values.
    #[must_use]
    pub fn compute(
        incoming_host: Option<&str>,
        incoming_demand_bytes: u64,
        excluded_host_bytes: u64,
        total_committed: u64,
        budget_bytes: u64,
    ) -> Self {
        let other_residents_bytes = effective_other_vram(total_committed, excluded_host_bytes);
        let admitted = budget_bytes == 0
            || other_residents_bytes.saturating_add(incoming_demand_bytes) <= budget_bytes;
        Self {
            incoming_host: incoming_host.map(str::to_owned),
            incoming_demand_bytes,
            excluded_host_bytes,
            other_residents_bytes,
            budget_bytes,
            admitted,
        }
    }
}

/// Temporarily lift up to `bytes` of per-device committed VRAM so a
/// replacement's per-device admission check matches the global budget
/// check's host exclusion. Returns the per-device amounts actually lifted;
/// the caller MUST pass them to [`restore_device_bytes`] under the same
/// lock before granting (or the lifted bytes would leak out of the
/// committed state).
fn lift_device_bytes(inner: &mut super::Inner, bytes: u64) -> Vec<u64> {
    let mut lifted = Vec::with_capacity(inner.devices.len());
    let mut remaining = bytes;
    for dev in inner.devices.iter_mut() {
        let take = dev.committed_vram_bytes.min(remaining);
        dev.committed_vram_bytes -= take;
        lifted.push(take);
        remaining -= take;
        if remaining == 0 {
            break;
        }
    }
    lifted
}

/// Exact inverse of [`lift_device_bytes`] (same iteration order, same
/// lock held throughout).
fn restore_device_bytes(inner: &mut super::Inner, lifted: &[u64]) {
    for (dev, take) in inner.devices.iter_mut().zip(lifted) {
        dev.committed_vram_bytes = dev.committed_vram_bytes.saturating_add(*take);
    }
}

impl Ledger {
    /// Acquire `demand` for `kind` and tag the lease with `host_id`: the
    /// lease's VRAM estimate is tracked per host (freed exactly once on
    /// drop), so a later [`Ledger::try_acquire_replacement`] for the same
    /// host can exclude it as "not another resident".
    pub fn try_acquire_for_host(
        &self,
        kind: ResourceKind,
        demand: Demand,
        host_id: &str,
    ) -> Result<super::Lease<'_>, AcquireError> {
        let mut lease = self.try_acquire_with_demand(kind, demand)?;
        let mut inner = lock(&self.inner);
        *inner
            .committed_by_host
            .entry(host_id.to_owned())
            .or_insert(0) += demand.vram_bytes;
        lease.host = Some((host_id.to_owned(), demand.vram_bytes));
        Ok(lease)
    }

    /// Admit a same-slot replacement for `incoming`: the budget check
    /// excludes the incoming host's own committed VRAM
    /// ([`effective_other_vram`]) while every other dimension (GPU slots,
    /// RAM, CPU threads) uses the standard admission arithmetic. The
    /// granted lease carries the host tag, keeping the per-host map exact
    /// across chained replacements.
    pub fn try_acquire_replacement(
        &self,
        kind: ResourceKind,
        demand: Demand,
        incoming: &LeaseSubject,
    ) -> Result<super::Lease<'_>, AcquireError> {
        let mut inner = lock(&self.inner);
        let request = DeviceDemand::from(demand);
        if let Some(what) = Ledger::oversized_request(&inner, request) {
            inner.counters.rejections_capacity[kind.slot()] += 1;
            return Err(AcquireError::Oversized { what });
        }
        if Ledger::exclusive_conflict(&inner, kind) {
            inner.counters.rejections_busy[kind.slot()] += 1;
            return Err(AcquireError::Busy);
        }
        let excluded_host_bytes = incoming
            .host_id
            .as_deref()
            .and_then(|host| inner.committed_by_host.get(host).copied())
            .unwrap_or(0);
        let replacement_committed = {
            let mut committed = inner.committed;
            committed.vram_bytes =
                effective_other_vram(inner.committed.vram_bytes, excluded_host_bytes);
            committed
        };
        if inner
            .config
            .capacities
            .exhausted(&replacement_committed, demand)
        {
            inner.counters.rejections_busy[kind.slot()] += 1;
            return Err(AcquireError::Busy);
        }
        // Exclude the incoming host's own bytes from the per-device
        // admission check too: `pick_device` consults per-device committed
        // VRAM, which still carries the same host bytes the global budget
        // check above already excluded (on the default single-device
        // ledger the device budget mirrors `capacities.vram_bytes`, so
        // skipping this turns a ticket-admitted replacement into a busy
        // rejection).
        let lifted = lift_device_bytes(&mut inner, excluded_host_bytes);
        let picked = Ledger::pick_device(&inner, kind, request);
        restore_device_bytes(&mut inner, &lifted);
        let Ok(picked) = picked else {
            inner.counters.rejections_busy[kind.slot()] += 1;
            return Err(AcquireError::Busy);
        };
        let mut lease = Ledger::grant(self, &mut inner, kind, demand, picked);
        if let Some(host_id) = &incoming.host_id {
            *inner.committed_by_host.entry(host_id.clone()).or_insert(0) += demand.vram_bytes;
            lease.host = Some((host_id.clone(), demand.vram_bytes));
        }
        if let Some(slug) = &incoming.model_slug {
            *inner.model_leases.entry(slug.clone()).or_insert(0) += 1;
            lease.model = Some(slug.clone());
        }
        Ok(lease)
    }

    /// Read-only diagnostics probe: what
    /// [`Ledger::try_acquire_replacement`] would decide right now, without
    /// acquiring or counting a rejection.
    #[must_use]
    pub fn replacement_diagnostic(
        &self,
        incoming_demand: Demand,
        incoming: &LeaseSubject,
    ) -> ReplacementDiagnostic {
        let inner = lock(&self.inner);
        let excluded_host_bytes = incoming
            .host_id
            .as_deref()
            .and_then(|host| inner.committed_by_host.get(host).copied())
            .unwrap_or(0);
        ReplacementDiagnostic::compute(
            incoming.host_id.as_deref(),
            incoming_demand.vram_bytes,
            excluded_host_bytes,
            inner.committed.vram_bytes,
            inner.config.capacities.vram_bytes,
        )
    }

    /// The VRAM this host's tagged leases currently commit (the value a
    /// replacement for that host excludes). `0` when the host holds
    /// nothing.
    #[must_use]
    pub fn committed_for_host(&self, host_id: &str) -> u64 {
        lock(&self.inner)
            .committed_by_host
            .get(host_id)
            .copied()
            .unwrap_or(0)
    }
}

#[cfg(test)]
mod tests;
