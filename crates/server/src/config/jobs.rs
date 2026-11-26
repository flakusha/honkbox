use std::time::Duration;

use crate::jobs::{DEFAULT_GC_MAX_BYTES, DEFAULT_GC_TTL};

use super::file::FileJobs;

/// `[jobs]` section: startup GC of `<data_dir>/jobs` + stale temp PNGs.
#[derive(Debug, Clone)]
pub struct JobsConfig {
    /// Age past which job bundles and stale temp files are removed.
    pub gc_ttl: Duration,
    /// Total size cap across job bundles; oldest bundles evicted first.
    pub gc_max_bytes: u64,
}

impl Default for JobsConfig {
    fn default() -> Self {
        Self {
            gc_ttl: DEFAULT_GC_TTL,
            gc_max_bytes: DEFAULT_GC_MAX_BYTES,
        }
    }
}

/// Resolve GC settings: defaults → `[jobs]` file keys → env overrides.
/// `gc_ttl` / `HONKBOX_GC_TTL` are seconds; `gc_max_bytes` /
/// `HONKBOX_GC_MAX_BYTES` are bytes. Invalid values warn and keep the
/// previous stage. Pure (env as args) so tests stay thread-safe.
pub(super) fn gc_settings(
    file: &FileJobs,
    ttl_env: Option<&str>,
    max_env: Option<&str>,
) -> JobsConfig {
    let mut cfg = JobsConfig::default();
    if let Some(secs) = file.gc_ttl {
        cfg.gc_ttl = Duration::from_secs(secs);
    }
    if let Some(bytes) = file.gc_max_bytes {
        cfg.gc_max_bytes = bytes;
    }
    if let Some(v) = ttl_env
        && !v.is_empty()
        && let Ok(secs) = v.parse::<u64>()
    {
        cfg.gc_ttl = Duration::from_secs(secs);
    }
    if let Some(v) = max_env
        && !v.is_empty()
        && let Ok(bytes) = v.parse::<u64>()
    {
        cfg.gc_max_bytes = bytes;
    }
    cfg
}
