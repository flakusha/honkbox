//! Device-axis primitives for the residency ledger (`TASK-multi-gpu-device-axis`).
//!
//! Pure in-memory inventory and affinity types — zero external dependencies,
//! keeping `honkbox-residency` dependency-free. A default single-GPU ledger
//! initializes one device (`gpu:0`) matching `capacities.gpu_slots`, so
//! callers that express no affinity see the exact pre-device single-slot
//! semantics.

use std::fmt;

use crate::Demand;

/// Stable logical GPU device identifier within a ledger's device inventory.
///
/// Formats as `"gpu:<index>"` (e.g. `"gpu:0"`, `"gpu:1"`). `Copy` so it can
/// travel inside `DeviceAffinity` and `Waiter` without heap allocation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DeviceId(u32);

impl DeviceId {
    /// Construct a device id from its zero-based inventory index.
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// Zero-based index of this device.
    #[must_use]
    pub const fn index(self) -> u32 {
        self.0
    }

    /// Canonical wire label (`"gpu:<index>"`).
    #[must_use]
    pub fn label(self) -> String {
        format!("gpu:{}", self.0)
    }
}

impl fmt::Display for DeviceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "gpu:{}", self.0)
    }
}

/// Device placement affinity on a reservation request.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum DeviceAffinity {
    /// Admit on any device with headroom (least-loaded first, then inventory order).
    #[default]
    Any,
    /// Require this specific device; never fall back to another device.
    Only(DeviceId),
    /// Prefer this device when it has headroom; otherwise fall back to any other free device.
    Prefer(DeviceId),
}

/// Resource demand paired with an explicit [`DeviceAffinity`].
///
/// Built via [`Demand::with_affinity`] or [`DeviceDemand::from`]; keeps
/// existing [`Demand`] struct literals source-compatible across the workspace.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DeviceDemand {
    /// Quantitative resource demand (GPU slots, VRAM/RAM bytes, CPU threads).
    pub demand: Demand,
    /// Device placement preference for GPU-bearing work (ignored when `gpu_slots == 0`).
    pub affinity: DeviceAffinity,
}

impl DeviceDemand {
    /// Construct a device-aware demand explicitly.
    #[must_use]
    pub const fn new(demand: Demand, affinity: DeviceAffinity) -> Self {
        Self { demand, affinity }
    }
}

impl From<Demand> for DeviceDemand {
    fn from(demand: Demand) -> Self {
        Self {
            demand,
            affinity: DeviceAffinity::Any,
        }
    }
}

/// One GPU device registered in a [`crate::Ledger`]'s device inventory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceSlot {
    /// Stable device identifier.
    pub id: DeviceId,
    /// Human/API label surfaced in job status and capabilities (e.g. `"gpu:0"`).
    pub name: String,
    /// Concurrent GPU slots available on this device (default `1` = mutually exclusive).
    pub gpu_slots: u32,
    /// Per-device VRAM budget in bytes (`0` = unmanaged).
    pub vram_bytes: u64,
}

impl DeviceSlot {
    /// Construct a single-slot (mutually exclusive) device with canonical label `"gpu:<index>"`.
    #[must_use]
    pub fn single(index: u32) -> Self {
        let id = DeviceId::new(index);
        Self {
            id,
            name: id.label(),
            gpu_slots: 1,
            vram_bytes: 0,
        }
    }

    /// Construct a device slot with explicit label, slot count, and VRAM budget.
    #[must_use]
    pub fn with_capacity(
        id: DeviceId,
        name: impl Into<String>,
        gpu_slots: u32,
        vram_bytes: u64,
    ) -> Self {
        Self {
            id,
            name: name.into(),
            gpu_slots,
            vram_bytes,
        }
    }
}

/// Read-only per-device occupancy snapshot returned by [`crate::Ledger::devices`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceSlotSnapshot {
    /// Device identifier.
    pub id: DeviceId,
    /// Device label (`"gpu:0"`, …).
    pub name: String,
    /// Configured GPU slots on this device.
    pub gpu_slots: u32,
    /// Currently leased GPU slots on this device.
    pub committed_gpu_slots: u32,
    /// Configured per-device VRAM budget (`0` = unmanaged).
    pub vram_bytes: u64,
    /// Currently committed VRAM estimate on this device.
    pub committed_vram_bytes: u64,
    /// Number of active leases bound to this device.
    pub running_leases: u32,
}

#[derive(Debug, Clone)]
pub(crate) struct DeviceState {
    pub(crate) slot: DeviceSlot,
    pub(crate) committed_gpu_slots: u32,
    pub(crate) committed_vram_bytes: u64,
    pub(crate) running_leases: u32,
    pub(crate) exclusive_held: bool,
}

impl DeviceState {
    pub(crate) fn new(slot: DeviceSlot) -> Self {
        Self {
            slot,
            committed_gpu_slots: 0,
            committed_vram_bytes: 0,
            running_leases: 0,
            exclusive_held: false,
        }
    }

    pub(crate) fn snapshot(&self) -> DeviceSlotSnapshot {
        DeviceSlotSnapshot {
            id: self.slot.id,
            name: self.slot.name.clone(),
            gpu_slots: self.slot.gpu_slots,
            committed_gpu_slots: self.committed_gpu_slots,
            vram_bytes: self.slot.vram_bytes,
            committed_vram_bytes: self.committed_vram_bytes,
            running_leases: self.running_leases,
        }
    }

    pub(crate) fn fits_capacity(&self, demand: Demand) -> bool {
        u64::from(demand.gpu_slots) <= u64::from(self.slot.gpu_slots)
            && (self.slot.vram_bytes == 0 || demand.vram_bytes <= self.slot.vram_bytes)
    }

    pub(crate) fn can_admit(&self, demand: Demand, exclusive: bool, multi_device: bool) -> bool {
        if u64::from(self.committed_gpu_slots.saturating_add(demand.gpu_slots))
            > u64::from(self.slot.gpu_slots)
        {
            return false;
        }
        if self.slot.vram_bytes > 0
            && self.committed_vram_bytes.saturating_add(demand.vram_bytes) > self.slot.vram_bytes
        {
            return false;
        }
        if multi_device && self.exclusive_held {
            return false;
        }
        if exclusive && self.running_leases > 0 {
            return false;
        }
        true
    }
}
