use std::path::{Path, PathBuf};

use super::file::FilePython;
use super::util::{clean_slugs, expand_home};

/// Default `[python] timeout_secs`.
pub const DEFAULT_PYTHON_TIMEOUT_SECS: u64 = 300;

/// Resolved `[python]` sidecar settings. `venv` is derived from the final
/// data dir in `load` (default `<data_dir>/sidecar/venv`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PythonConfig {
    pub enabled: bool,
    pub venv: PathBuf,
    pub timeout_secs: u64,
    pub model_allowlist: Vec<String>,
}

impl Default for PythonConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            venv: PathBuf::from("sidecar/venv"),
            timeout_secs: DEFAULT_PYTHON_TIMEOUT_SECS,
            model_allowlist: Vec::new(),
        }
    }
}

/// Default `[python] venv`: `<data_dir>/sidecar/venv`, or the relative
/// `sidecar/venv` when no data dir is known. Pure.
pub(super) fn python_venv_default(data_dir: Option<&Path>) -> PathBuf {
    data_dir.map_or_else(
        || PathBuf::from("sidecar/venv"),
        |dir| dir.join("sidecar/venv"),
    )
}

/// Resolve `[python]` from the file stage plus the final data dir. Pure.
pub(super) fn resolve_python(file: &FilePython, data_dir: Option<&Path>) -> PythonConfig {
    PythonConfig {
        enabled: file.enabled.unwrap_or(false),
        venv: file
            .venv
            .as_deref()
            .map_or_else(|| python_venv_default(data_dir), expand_home),
        timeout_secs: file.timeout_secs.unwrap_or(DEFAULT_PYTHON_TIMEOUT_SECS),
        model_allowlist: clean_slugs(file.model_allowlist.iter().flatten().map(String::as_str)),
    }
}
