use std::time::Duration;

use super::file::FileSwap;
use super::models::{DEFAULT_SWAP_MAX_LOADED, DEFAULT_SWAP_TTL_SECS};
use super::util::clean_slugs;

/// Per-request `ttl_seconds` cap (`max_ttl_secs`): 24 h. Advice above the cap
/// is clamped at the route with a `warn!` (never a 400) so a third-party
/// client cannot out-stay the residency budget a server operator chose.
pub const DEFAULT_SWAP_MAX_TTL_SECS: u64 = 86_400;

/// `[swap]` section: LLM load-on-demand + idle eviction (P1 of the
/// llama-swap parity plan). Effective only when the chat backend is a real
/// file backend (`--llm-backend llama-cpp`); stub servers ignore it entirely
/// and keep the single static stub pipeline.
#[derive(Debug, Clone)]
pub struct SwapConfig {
    /// Master switch (file/env). Effective swap = this AND a real LLM
    /// backend, so a llama-cpp server gets JIT loading by default and a
    /// stub server keeps its zero-cost stub.
    pub enabled: bool,
    /// Idle time before an LLM pipeline is evictable (`llm_ttl_secs`); a
    /// request's `ttl_seconds` advice raises the entry's window per touch
    /// (`max(remaining, own)`), never past `max_ttl`.
    pub llm_ttl: Duration,
    /// Warm-pipeline LRU capacity (`llm_max_loaded`, clamped to >= 1);
    /// `1` = the incoming model replaces the resident.
    pub llm_max_loaded: usize,
    /// Ceiling on any per-entry residency window (`max_ttl_secs`, at least
    /// 1s): per-request `ttl_seconds` over the cap is clamped at the route,
    /// and the swap manager re-caps defensively.
    pub max_ttl: Duration,
    /// Slugs that never auto-evict and ignore per-request `ttl_seconds`
    /// entirely (`pin`; llama-swap `persistent`) — pin outranks client
    /// advice.
    pub pin: Vec<String>,
    /// Opt-in resident-bytes ceiling (`max_resident_bytes`): when `Some`,
    /// the swap trim evicts expired entries first, then LRU, then drops
    /// recorded K/V before evicting further weights. `None` (the default)
    /// keeps the `llm_max_loaded` count-cap semantics unchanged — no
    /// calibrated default exists, so the cap never evicts hot models on
    /// uncalibrated estimates.
    pub max_resident_bytes: Option<u64>,
    /// Opt-in rendered-prefix layout diagnostics
    /// (`prefix_layout_diagnostics`): observation only — admission,
    /// generation, response bytes, and cache keys are never altered.
    pub prefix_layout_diagnostics: bool,
}

impl Default for SwapConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            llm_ttl: Duration::from_secs(DEFAULT_SWAP_TTL_SECS),
            llm_max_loaded: DEFAULT_SWAP_MAX_LOADED,
            max_ttl: Duration::from_secs(DEFAULT_SWAP_MAX_TTL_SECS),
            pin: Vec::new(),
            max_resident_bytes: None,
            prefix_layout_diagnostics: false,
        }
    }
}

/// Resolve `[swap]` settings: defaults → file keys → env overrides.
/// `llm_ttl_secs` / `HONKBOX_SWAP_LLM_TTL` and `max_ttl_secs` /
/// `HONKBOX_SWAP_MAX_TTL` are seconds (`max_ttl` clamped to at least 1: a
/// `0` cap would use-then-unload every entry, silently overriding
/// `llm_ttl_secs`); `llm_max_loaded` / `HONKBOX_SWAP_LLM_MAX_LOADED` is a
/// count clamped to at least 1 (a `0` capacity would evict every entry
/// immediately, including the one a request just asked for). `pin` /
/// `HONKBOX_SWAP_PIN` is a slug list; the env form is comma-separated and
/// replaces the file key. Invalid env values warn-and-keep, matching the GC
/// knobs. Pure (env as args) so tests stay thread-safe.
#[allow(clippy::too_many_arguments)]
pub(super) fn swap_settings(
    file: &FileSwap,
    ttl_env: Option<&str>,
    max_env: Option<&str>,
    max_ttl_env: Option<&str>,
    pin_env: Option<&str>,
    max_resident_env: Option<&str>,
    prefix_diag_env: Option<&str>,
) -> SwapConfig {
    let mut cfg = SwapConfig {
        enabled: true,
        llm_ttl: Duration::from_secs(DEFAULT_SWAP_TTL_SECS),
        llm_max_loaded: DEFAULT_SWAP_MAX_LOADED,
        max_ttl: Duration::from_secs(DEFAULT_SWAP_MAX_TTL_SECS),
        pin: Vec::new(),
        max_resident_bytes: None,
        prefix_layout_diagnostics: false,
    };
    if let Some(enabled) = file.enabled {
        cfg.enabled = enabled;
    }
    if let Some(secs) = file.llm_ttl_secs {
        cfg.llm_ttl = Duration::from_secs(secs);
    }
    if let Some(count) = file.llm_max_loaded {
        cfg.llm_max_loaded = count.max(1);
    }
    if let Some(secs) = file.max_ttl_secs {
        cfg.max_ttl = Duration::from_secs(secs.max(1));
    }
    if let Some(slugs) = &file.pin {
        cfg.pin = clean_slugs(slugs);
    }
    if let Some(bytes) = file.max_resident_bytes {
        cfg.max_resident_bytes = Some(bytes);
    }
    if let Some(enabled) = file.prefix_layout_diagnostics {
        cfg.prefix_layout_diagnostics = enabled;
    }
    if let Some(v) = ttl_env
        && !v.is_empty()
        && let Ok(secs) = v.parse::<u64>()
    {
        cfg.llm_ttl = Duration::from_secs(secs);
    }
    if let Some(v) = max_env
        && !v.is_empty()
        && let Ok(count) = v.parse::<usize>()
    {
        cfg.llm_max_loaded = count.max(1);
    }
    if let Some(v) = max_ttl_env
        && !v.is_empty()
        && let Ok(secs) = v.parse::<u64>()
    {
        cfg.max_ttl = Duration::from_secs(secs.max(1));
    }
    if let Some(v) = pin_env
        && !v.is_empty()
    {
        cfg.pin = clean_slugs(v.split(','));
    }
    if let Some(v) = max_resident_env
        && !v.is_empty()
        && let Ok(bytes) = v.parse::<u64>()
    {
        cfg.max_resident_bytes = Some(bytes);
    }
    if let Some(v) = prefix_diag_env {
        match v.to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" => cfg.prefix_layout_diagnostics = true,
            "0" | "false" | "no" => cfg.prefix_layout_diagnostics = false,
            _ => {}
        }
    }
    cfg
}
