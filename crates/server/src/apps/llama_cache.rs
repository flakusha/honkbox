#![allow(dead_code)]
//! Feature-detected persistent prompt cache configuration for managed `llama-server`.
//!
//! Probes the deployed `llama-server` binary's `--help` output for an allowlisted
//! disk-cache flag (`--cache-disk` or `--slot-save-path`). Only when verified does
//! Honkbox create a private per-model-generation directory under
//! `<data_dir>/cache/llama-server/<generation>/` and pass the allowlisted flag.
//! Unsupported binaries receive no unknown flags (named no-op).
//!
//! Honkbox never deserializes or reinterprets llama.cpp's native cache files.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::UNIX_EPOCH;

use sha2::{Digest as _, Sha256};

#[cfg(unix)]
use std::os::unix::fs::PermissionsExt as _;

/// Default disk cache cap in MiB when `--cache-disk-max-size` is supported.
pub const DEFAULT_CACHE_MAX_MIB: u64 = 4096;

/// Allowlisted disk prompt-cache flags recognized from `llama-server --help`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LlamaCacheFlag {
    /// Upstream `--cache-disk <dir>` persistent prompt cache flag.
    CacheDisk,
    /// Legacy `--slot-save-path <dir>` slot persistence directory flag.
    SlotSavePath,
}

impl LlamaCacheFlag {
    /// Exact CLI flag passed to `llama-server`.
    #[must_use]
    pub const fn as_flag(self) -> &'static str {
        match self {
            Self::CacheDisk => "--cache-disk",
            Self::SlotSavePath => "--slot-save-path",
        }
    }
}

/// Result of probing a `llama-server` binary's `--help` output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LlamaCacheProbe {
    pub supported_flag: Option<LlamaCacheFlag>,
    pub supports_max_size: bool,
    pub reason: &'static str,
}

/// Outcome of configuring persistent prompt caching for a managed `llama-server` launch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CacheConfigOutcome {
    /// Binary supports an allowlisted flag and the private directory was prepared.
    Configured {
        flag: LlamaCacheFlag,
        dir: PathBuf,
        args: Vec<String>,
    },
    /// Binary does not support disk caching (or no `data_dir` was provided): named no-op.
    Unsupported { reason: &'static str },
}

/// Feature-detected prompt-cache outcome of one managed launch (additive
/// status + capabilities field). Labels only: never a path, prompt, or key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheReport {
    /// `"configured"` or `"unsupported"`.
    pub state: &'static str,
    /// The allowlisted flag passed, when configured.
    pub flag: Option<&'static str>,
    /// Named no-op reason, when unsupported.
    pub reason: Option<&'static str>,
}

impl From<&CacheConfigOutcome> for CacheReport {
    fn from(outcome: &CacheConfigOutcome) -> Self {
        match outcome {
            CacheConfigOutcome::Configured { flag, .. } => Self {
                state: "configured",
                flag: Some(flag.as_flag()),
                reason: None,
            },
            CacheConfigOutcome::Unsupported { reason } => Self {
                state: "unsupported",
                flag: None,
                reason: Some(reason),
            },
        }
    }
}

/// Launch-time seam: feature-detect the binary and return the report plus the
/// argv to append (empty unless verified). No model means a named no-op.
#[must_use]
pub fn launch_cache(
    program: &Path,
    model: Option<&Path>,
    data_dir: Option<&Path>,
) -> (CacheReport, Vec<String>) {
    let Some(model) = model else {
        return (
            CacheReport {
                state: "unsupported",
                flag: None,
                reason: Some("no_model"),
            },
            Vec::new(),
        );
    };
    let outcome = configure_cache_args(program, model, data_dir, None);
    let args = match &outcome {
        CacheConfigOutcome::Configured { args, .. } => args.clone(),
        CacheConfigOutcome::Unsupported { .. } => Vec::new(),
    };
    (CacheReport::from(&outcome), args)
}

/// Bounded engine-owned cache counters (zero prompt, key, or model-slug labels).
///
/// Restart restores are tracked separately from warm in-process reuse.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LlamaCacheMetricsSnapshot {
    pub warm_hits: u64,
    pub restart_restores: u64,
    pub errors: u64,
}

static WARM_HITS: AtomicU64 = AtomicU64::new(0);
static RESTART_RESTORES: AtomicU64 = AtomicU64::new(0);
static CACHE_ERRORS: AtomicU64 = AtomicU64::new(0);

/// Record one warm in-process prompt-cache hit.
pub fn record_warm_hit() {
    WARM_HITS.fetch_add(1, Ordering::Relaxed);
}

/// Record one cross-restart disk prompt-cache restore.
pub fn record_restart_restore() {
    RESTART_RESTORES.fetch_add(1, Ordering::Relaxed);
}

/// Record one persistent prompt-cache error.
pub fn record_cache_error() {
    CACHE_ERRORS.fetch_add(1, Ordering::Relaxed);
}

/// Snapshot the bounded persistent prompt-cache counters.
#[must_use]
pub fn metrics_snapshot() -> LlamaCacheMetricsSnapshot {
    LlamaCacheMetricsSnapshot {
        warm_hits: WARM_HITS.load(Ordering::Relaxed),
        restart_restores: RESTART_RESTORES.load(Ordering::Relaxed),
        errors: CACHE_ERRORS.load(Ordering::Relaxed),
    }
}

/// Parse `llama-server --help` text for allowlisted persistent cache flags.
#[must_use]
pub fn probe_help_text(help_text: &str) -> LlamaCacheProbe {
    let has_token = |flag: &str| {
        help_text.split_whitespace().any(|tok| {
            let trimmed = tok.trim_end_matches([',', ':', ';']);
            trimmed == flag || trimmed.starts_with(&format!("{flag}="))
        })
    };

    if has_token("--cache-disk") {
        return LlamaCacheProbe {
            supported_flag: Some(LlamaCacheFlag::CacheDisk),
            supports_max_size: has_token("--cache-disk-max-size"),
            reason: "supported",
        };
    }
    if has_token("--slot-save-path") {
        return LlamaCacheProbe {
            supported_flag: Some(LlamaCacheFlag::SlotSavePath),
            supports_max_size: false,
            reason: "supported",
        };
    }
    LlamaCacheProbe {
        supported_flag: None,
        supports_max_size: false,
        reason: "flag_unsupported",
    }
}

/// Probe a deployed `llama-server` binary by running `<program> --help`.
#[must_use]
pub fn probe_binary(program: &Path) -> LlamaCacheProbe {
    let Ok(output) = Command::new(program)
        .arg("--help")
        .stdin(Stdio::null())
        .output()
    else {
        return LlamaCacheProbe {
            supported_flag: None,
            supports_max_size: false,
            reason: "probe_failed",
        };
    };
    let mut combined = String::from_utf8_lossy(&output.stdout).into_owned();
    if !output.stderr.is_empty() {
        combined.push('\n');
        combined.push_str(&String::from_utf8_lossy(&output.stderr));
    }
    probe_help_text(&combined)
}

/// Compute an opaque, bounded 32-hex-char generation identifier for a model file.
///
/// Incorporates the canonical path (when resolvable) plus file size and modification
/// timestamp so replacing model bytes or switching models selects a different cache
/// directory without exposing the raw filename or any prompt/key material.
///
/// # Errors
/// Returns an error string if the model path is empty.
pub fn model_generation_id(model_path: &Path) -> Result<String, String> {
    if model_path.as_os_str().is_empty() {
        return Err("model path is empty".to_owned());
    }
    let resolved = std::fs::canonicalize(model_path).unwrap_or_else(|_| model_path.to_path_buf());
    let mut hasher = Sha256::new();
    hasher.update(resolved.to_string_lossy().as_bytes());
    hasher.update([0_u8]);
    if let Ok(meta) = std::fs::metadata(&resolved) {
        hasher.update(meta.len().to_le_bytes());
        if let Ok(modified) = meta.modified()
            && let Ok(dur) = modified.duration_since(UNIX_EPOCH)
        {
            hasher.update(dur.as_secs().to_le_bytes());
            hasher.update(dur.subsec_nanos().to_le_bytes());
        }
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(32);
    for byte in &digest[..16] {
        let _ = write!(&mut hex, "{byte:02x}");
    }
    Ok(hex)
}

/// Create `<data_dir>/cache/llama-server/<generation_id>/` with private (`0o700`) permissions.
///
/// # Errors
/// Returns an error string if directory creation or permission hardening fails.
pub fn prepare_cache_dir(data_dir: &Path, generation_id: &str) -> Result<PathBuf, String> {
    let dir = data_dir
        .join("cache")
        .join("llama-server")
        .join(generation_id);
    std::fs::create_dir_all(&dir).map_err(|err| format!("llama-server cache dir: {err}"))?;
    #[cfg(unix)]
    std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700))
        .map_err(|err| format!("llama-server cache dir mode: {err}"))?;
    Ok(dir)
}

/// Probe `program` and, when supported, prepare the bounded private cache directory
/// and return the allowlisted argv flags to append to the `llama-server` launch.
#[must_use]
pub fn configure_cache_args(
    program: &Path,
    model_path: &Path,
    data_dir: Option<&Path>,
    max_size_mib: Option<u64>,
) -> CacheConfigOutcome {
    let Some(data_dir) = data_dir else {
        return CacheConfigOutcome::Unsupported {
            reason: "no_data_dir",
        };
    };
    let probe = probe_binary(program);
    let Some(flag) = probe.supported_flag else {
        return CacheConfigOutcome::Unsupported {
            reason: probe.reason,
        };
    };
    let Ok(gen_id) = model_generation_id(model_path) else {
        record_cache_error();
        return CacheConfigOutcome::Unsupported {
            reason: "invalid_model_path",
        };
    };
    let Ok(dir) = prepare_cache_dir(data_dir, &gen_id) else {
        record_cache_error();
        return CacheConfigOutcome::Unsupported {
            reason: "cache_dir_unavailable",
        };
    };
    let mut args = vec![
        flag.as_flag().to_owned(),
        dir.to_string_lossy().into_owned(),
    ];
    if probe.supports_max_size {
        let cap = max_size_mib.unwrap_or(DEFAULT_CACHE_MAX_MIB);
        args.push("--cache-disk-max-size".to_owned());
        args.push(cap.to_string());
    }
    CacheConfigOutcome::Configured { flag, dir, args }
}
