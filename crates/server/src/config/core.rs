use std::ffi::OsString;
use std::path::PathBuf;
use std::time::Duration;

use super::file::{FileCore, FileTools};
use super::models::{DEFAULT_ARTIFACT_MAX_BYTES, DEFAULT_QUEUE_WAIT_SECS, MAX_QUEUE_WAIT};
use super::util::expand_home;

/// Env var overriding the data dir (`--data-dir` flag wins over it).
pub const DATA_DIR_ENV: &str = "HONKBOX_DATA_DIR";

/// An absolute, non-empty path value; empty or relative values (a common
/// malformed `$XDG_STATE_HOME`/env) count as unset per the XDG spec.
pub(super) fn clean(value: Option<OsString>) -> Option<PathBuf> {
    value
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
}

/// XDG-state default: `$XDG_STATE_HOME/honkbox`, else
/// `$HOME/.local/state/honkbox`. Pure (args, not process env).
pub(super) fn default_data_dir(xdg: Option<OsString>, home: Option<OsString>) -> Option<PathBuf> {
    if let Some(dir) = clean(xdg) {
        return Some(dir.join("honkbox"));
    }
    clean(home).map(|h| h.join(".local/state/honkbox"))
}

/// Resolve the data dir WITHOUT the config-file stage (pure, so tests stay
/// thread-safe): `--data-dir` flag > `HONKBOX_DATA_DIR` env > XDG default.
/// This is the file-*locating* chain: it reads no file and no cwd, so
/// `<data_dir>/honkbox.toml` works without circularity.
pub(super) fn resolve_data_dir(
    cli: Option<PathBuf>,
    env: Option<OsString>,
    xdg: Option<OsString>,
    home: Option<OsString>,
) -> Option<PathBuf> {
    if let Some(dir) = cli {
        return Some(dir);
    }
    if let Some(dir) = clean(env) {
        return Some(dir);
    }
    default_data_dir(xdg, home)
}

/// Located data dir (pure-env default, no config file): flag > `HONKBOX_DATA_DIR` env > XDG default.
/// Same location as `honkbox.toml`; does not apply `[core] data_dir` file refinement.
pub fn located_data_dir(cli_dir: Option<PathBuf>) -> Option<PathBuf> {
    resolve_data_dir(
        cli_dir,
        std::env::var_os(DATA_DIR_ENV),
        std::env::var_os("XDG_STATE_HOME"),
        std::env::var_os("HOME"),
    )
}

/// Final data dir: flag > env > `[core] data_dir` file key > located default
/// (pure-env chain). The file key is skipped whenever the flag or env already
/// decided (they outrank it); an empty or relative file key is ignored with a
/// returned warning (absolute paths only). Pure (args, not process env); the
/// warning is returned because `load` runs before `logging::init`.
pub(super) fn finalize_data_dir(
    cli_dir: Option<PathBuf>,
    env_dir: Option<OsString>,
    file: &FileCore,
    located: Option<PathBuf>,
    warnings: &mut Vec<String>,
) -> Option<PathBuf> {
    let explicit = cli_dir.or_else(|| clean(env_dir));
    explicit.or_else(|| {
        file.data_dir
            .as_deref()
            .and_then(|raw| {
                let expanded = expand_home(raw);
                if expanded.is_absolute() {
                    Some(expanded)
                } else {
                    warnings.push(format!(
                        "ignoring relative [core] data_dir {raw:?}; use an absolute path"
                    ));
                    None
                }
            })
            .or(located)
    })
}

/// Resolved `[server]` serving knobs. Currently one: the REQ-6 Option A
/// admission-queue bound (`queue_wait_secs`); `Duration::ZERO` keeps the
/// pre-REQ-6 immediate-429 behavior (queueing disabled).
#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// `[server] queue_wait_secs` (env `HONKBOX_QUEUE_WAIT_SECS`), installed
    /// on the admission queue at serve startup.
    pub queue_wait: Duration,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            queue_wait: Duration::from_secs(DEFAULT_QUEUE_WAIT_SECS),
        }
    }
}

/// Resolve the `[server] queue_wait_secs` knob (REQ-6 Option A): defaults
/// → file key → env override (`HONKBOX_QUEUE_WAIT_SECS`, seconds). Invalid
/// env values warn-and-keep the previous stage, matching the GC/swap
/// knobs; `0` disables queueing (immediate 429). Huge values are clamped to
/// [`MAX_QUEUE_WAIT`] so the admission deadline cannot overflow. Pure (env
/// as args) so tests stay thread-safe.
pub(super) fn server_settings(file: Option<u64>, env: Option<&str>) -> ServerConfig {
    let mut cfg = ServerConfig::default();
    if let Some(secs) = file {
        cfg.queue_wait = Duration::from_secs(secs).min(MAX_QUEUE_WAIT);
    }
    if let Some(v) = env
        && !v.is_empty()
        && let Ok(secs) = v.parse::<u64>()
    {
        cfg.queue_wait = Duration::from_secs(secs).min(MAX_QUEUE_WAIT);
    }
    cfg
}

/// Resolve the `[artifacts] max_artifact_bytes` knob
/// (TASK-binary-artifact-api): defaults → file key → env override
/// (`HONKBOX_ARTIFACT_MAX_BYTES`). A `0` would reject every artifact, so it
/// warns and keeps the previous stage (a misconfigured cap should be loud,
/// not a silent full stop). Pure (env as args) so tests stay thread-safe;
/// warnings are returned for the caller to emit after `logging::init` (a
/// `tracing::warn!` here would fire before the subscriber exists).
pub(super) fn artifact_settings(
    file: Option<u64>,
    env: Option<&str>,
    warnings: &mut Vec<String>,
) -> u64 {
    let mut cap = DEFAULT_ARTIFACT_MAX_BYTES;
    if let Some(bytes) = file {
        if bytes > 0 {
            cap = bytes;
        } else {
            warnings.push(
                "[artifacts] max_artifact_bytes = 0 would reject every artifact; keeping the default"
                    .to_owned(),
            );
        }
    }
    if let Some(raw) = env.filter(|raw| !raw.is_empty()) {
        match raw.parse::<u64>() {
            Ok(0) => warnings.push(format!(
                "HONKBOX_ARTIFACT_MAX_BYTES = 0 would reject every artifact; keeping {cap}"
            )),
            Ok(bytes) => cap = bytes,
            Err(_) => {
                warnings.push(format!(
                    "HONKBOX_ARTIFACT_MAX_BYTES {raw:?} is not a number; keeping {cap}"
                ));
            }
        }
    }
    cap
}

/// `[tools]` external-engine discovery settings (TASK-external-tool-registry).
/// `None` paths/URLs let the probe crate use `PATH` / its loopback default.
#[derive(Debug, Clone)]
pub struct ExternalToolsConfig {
    /// Blender executable; `None` resolves `blender` on `PATH`.
    pub blender_path: Option<PathBuf>,
    /// `ComfyUI` base URL; `None` uses the crate's loopback default.
    pub comfyui_url: Option<String>,
    /// `OpenSCAD` executable; `None` resolves `openscad` on `PATH`.
    pub openscad_path: Option<PathBuf>,
    /// Material Maker executable; `None` resolves `materialmaker` on `PATH`.
    pub materialmaker_path: Option<PathBuf>,
    /// Operator-licensed `sbsrender` executable; `None` resolves on `PATH`.
    pub sbsrender_path: Option<PathBuf>,
    /// Optional `llama-server` base URL. `None` probes the binary only;
    /// `Some` also probes `/health` + `/v1/models` before claiming a capability.
    pub llama_server_url: Option<String>,
    /// `Tesseract` executable; `None` resolves `tesseract` on `PATH`.
    pub tesseract_path: Option<PathBuf>,
    /// `ImageMagick` executable; `None` resolves `magick` on `PATH`.
    pub imagemagick_path: Option<PathBuf>,
    /// Traineddata directory the OCR cache identity hashes; `None` falls
    /// back to `TESSDATA_PREFIX`, then conventional system locations.
    pub tessdata_dir: Option<PathBuf>,
    /// Probe timeout; bounded so a hung binary never blocks startup.
    pub timeout: Duration,
}

impl ExternalToolsConfig {
    /// Hand the resolved settings to the discovery crate.
    pub fn into_probe_config(self) -> honkbox_external_tools::Config {
        honkbox_external_tools::Config {
            blender_path: self.blender_path,
            comfyui_url: self.comfyui_url,
            materialmaker_path: self.materialmaker_path,
            sbsrender_path: self.sbsrender_path,
            openscad_path: self.openscad_path,
            llama_server_url: self.llama_server_url,
            tesseract_path: self.tesseract_path,
            imagemagick_path: self.imagemagick_path,
            tessdata_dir: self.tessdata_dir,
            timeout: self.timeout,
        }
    }
}

/// Resolve `[tools]` paths/URLs and the bounded probe timeout. Pure.
pub(super) fn resolve_tools(file: FileTools) -> ExternalToolsConfig {
    ExternalToolsConfig {
        blender_path: file.blender_path.map(|p| expand_home(&p)),
        openscad_path: file.openscad_path.map(|p| expand_home(&p)),
        materialmaker_path: file.materialmaker_path.map(|p| expand_home(&p)),
        sbsrender_path: file.sbsrender_path.map(|p| expand_home(&p)),
        comfyui_url: file.comfyui_url,
        llama_server_url: file.llama_server_url,
        tesseract_path: file.tesseract_path.map(|p| expand_home(&p)),
        imagemagick_path: file.imagemagick_path.map(|p| expand_home(&p)),
        tessdata_dir: file.tessdata_dir.map(|p| expand_home(&p)),
        timeout: Duration::from_secs(file.timeout_secs.unwrap_or(5).clamp(1, 3600)),
    }
}
