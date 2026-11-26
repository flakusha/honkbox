//! Shared serialization for tests that need the process-wide SD residency slot.

use std::sync::{Mutex, MutexGuard};

static SD_LEASE_LOCK: Mutex<()> = Mutex::new(());

/// Hold this guard for as long as the SD lease is held.
pub fn sd_lease_guard() -> MutexGuard<'static, ()> {
    SD_LEASE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}
