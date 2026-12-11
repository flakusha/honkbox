use std::path::PathBuf;

use super::util::expand_home;

/// How an operator-declared app is launched. Config-only: no HTTP request may
/// name a binary, installation root or script.
///
/// - `path`: an explicit binary, absolute or resolved on `PATH`.
/// - `installation`: an operator-declared `ComfyUI` repo root; honkbox runs its
///   `.venv/bin/python main.py` from that root (mirrors the soft-fork's
///   `scripts/local_common.py` layout).
/// - `script`: an operator-declared custom launcher (for example the
///   soft-fork's `scripts/start_local.py`), run with that installation's venv
///   python. The launcher's own fixed arguments stay inside the operator's
///   script; honkbox never interpolates a shell string.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ManagedAppLaunch {
    Path,
    Installation,
    Script,
}

impl ManagedAppLaunch {
    /// Parse the config value; unknown modes are a fatal config error, never
    /// a best-effort guess at an argv.
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw {
            "path" => Ok(Self::Path),
            "installation" => Ok(Self::Installation),
            "script" => Ok(Self::Script),
            other => Err(format!("unknown managed app launch mode {other:?}")),
        }
    }

    /// Stable lowercase value (`path` / `installation` / `script`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Path => "path",
            Self::Installation => "installation",
            Self::Script => "script",
        }
    }
}

/// Which fixed ledger kind a managed app reserves while it lives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ManagedAppResource {
    Llm,
    Comfy,
}

impl ManagedAppResource {
    /// Parse the config value (`llm` / `comfy`).
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw {
            "llm" => Ok(Self::Llm),
            "comfy" => Ok(Self::Comfy),
            other => Err(format!("unknown managed app resource kind {other:?}")),
        }
    }

    /// Stable lowercase value for status responses.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Llm => "llm",
            Self::Comfy => "comfy",
        }
    }
}

/// One managed CLI app. Present in config does not mean running: `enabled`
/// must be `true` and `POST /v1/apps/{id}/start` must be called explicitly.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)] // flat operator declaration, like FileApp
pub struct ManagedAppConfig {
    pub enabled: bool,
    pub launch: ManagedAppLaunch,
    pub binary: Option<PathBuf>,
    pub installation: Option<PathBuf>,
    pub script: Option<PathBuf>,
    pub model: Option<PathBuf>,
    /// Managed llama-server only: opt-in engine-owned disk prompt cache.
    /// Off by default; enabling it only asks the binary for a verified
    /// allowlisted flag and never parses engine cache state.
    pub disk_prompt_cache: bool,
    /// Loopback TCP host, or `unix` for the llama-server socket under
    /// `<data_dir>/apps/<id>/`. Anything else is a fatal config error.
    pub host: String,
    /// Explicit loopback TCP port; `None` asks the OS for an ephemeral one.
    pub port: Option<u16>,
    pub health_timeout_secs: u64,
    pub resource_kind: ManagedAppResource,
    /// llama-server managed backend (phase 1): `serve()` starts the child
    /// before advertising chat when `--llm-backend llama-server` is set.
    pub auto_start: bool,
    /// --n-gpu-layers N (0 = CPU); absent = binary default (all layers).
    pub n_gpu_layers: Option<u32>,
    /// --ctx-size N; absent = omit.
    pub n_ctx: Option<u32>,
    /// --threads N; absent = omit.
    pub threads: Option<u32>,
    /// --mmproj PATH; absent = sibling mmproj*.gguf discovery.
    pub mmproj: Option<PathBuf>,
    /// --embedding: serve POST /v1/embeddings on the same process.
    pub embedding: bool,
}

impl ManagedAppConfig {
    /// Defaults for one app kind: off, PATH launch, loopback bind and the
    /// llama-swap-style 120 s health budget (floor 15 s, applied at resolve).
    pub fn new(resource_kind: ManagedAppResource) -> Self {
        Self {
            enabled: false,
            launch: ManagedAppLaunch::Path,
            binary: None,
            installation: None,
            script: None,
            model: None,
            disk_prompt_cache: false,
            host: "127.0.0.1".to_owned(),
            port: None,
            health_timeout_secs: 120,
            resource_kind,
            auto_start: false,
            n_gpu_layers: None,
            n_ctx: None,
            threads: None,
            mmproj: None,
            embedding: false,
        }
    }
}

/// Resolved `[apps]` declarations. Both apps are off unless their table is
/// present and sets `enabled = true` (no auto-start, no auto-restart).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManagedAppsConfig {
    pub llama_server: ManagedAppConfig,
    pub comfyui: ManagedAppConfig,
}

impl Default for ManagedAppsConfig {
    fn default() -> Self {
        Self {
            llama_server: ManagedAppConfig::new(ManagedAppResource::Llm),
            comfyui: ManagedAppConfig::new(ManagedAppResource::Comfy),
        }
    }
}

/// `[apps]` tables: absent tables keep both apps off.
#[derive(Debug, Default, serde::Deserialize)]
pub(crate) struct FileApps {
    pub(crate) llama_server: Option<FileApp>,
    pub(crate) comfyui: Option<FileApp>,
}

/// One `[apps.<id>]` table. Every location is operator-owned; the HTTP
/// surface accepts only the app id and the start/stop verb.
#[derive(Debug, Default, serde::Deserialize)]
pub(crate) struct FileApp {
    pub(crate) enabled: Option<bool>,
    pub(crate) launch: Option<String>,
    pub(crate) binary: Option<String>,
    pub(crate) installation: Option<String>,
    pub(crate) script: Option<String>,
    pub(crate) model: Option<String>,
    pub(crate) host: Option<String>,
    pub(crate) port: Option<u16>,
    pub(crate) health_timeout_secs: Option<u64>,
    pub(crate) disk_prompt_cache: Option<bool>,
    pub(crate) resource_kind: Option<String>,
    pub(crate) auto_start: Option<bool>,
    pub(crate) n_gpu_layers: Option<u32>,
    pub(crate) n_ctx: Option<u32>,
    pub(crate) threads: Option<u32>,
    pub(crate) mmproj: Option<String>,
    pub(crate) embedding: Option<bool>,
}

/// Resolve the two optional app tables. Invalid mode/kind/host values are
/// fatal: an operator typo must not turn into a surprise argv.
pub(crate) fn managed_apps_config(file: FileApps) -> Result<ManagedAppsConfig, String> {
    let mut out = ManagedAppsConfig::default();
    if let Some(raw) = file.llama_server {
        out.llama_server = managed_app_config(raw, ManagedAppResource::Llm, "apps.llama_server")?;
    }
    if let Some(raw) = file.comfyui {
        out.comfyui = managed_app_config(raw, ManagedAppResource::Comfy, "apps.comfyui")?;
    }
    Ok(out)
}

pub(super) fn managed_app_config(
    raw: FileApp,
    default_kind: ManagedAppResource,
    table: &str,
) -> Result<ManagedAppConfig, String> {
    let launch = ManagedAppLaunch::parse(raw.launch.as_deref().unwrap_or("path"))
        .map_err(|e| format!("{table}.{e}"))?;
    let resource_kind = match raw.resource_kind.as_deref() {
        None => default_kind,
        Some(value) => ManagedAppResource::parse(value).map_err(|e| format!("{table}.{e}"))?,
    };
    let host = raw.host.unwrap_or_else(|| "127.0.0.1".to_owned());
    if host != "127.0.0.1" && host != "::1" && host != "localhost" && host != "unix" {
        return Err(format!(
            "{table}.host must be loopback or \"unix\", got {host:?}"
        ));
    }
    if host == "unix" && resource_kind == ManagedAppResource::Comfy {
        return Err(format!(
            "{table}.host = \"unix\" is not supported by ComfyUI"
        ));
    }
    let mut out = ManagedAppConfig::new(resource_kind);
    out.enabled = raw.enabled.unwrap_or(false);
    out.launch = launch;
    out.binary = raw.binary.as_deref().map(expand_home);
    out.installation = raw.installation.as_deref().map(expand_home);
    out.script = raw.script.as_deref().map(expand_home);
    out.model = raw.model.as_deref().map(expand_home);
    out.disk_prompt_cache = raw.disk_prompt_cache.unwrap_or(false);
    out.host = host;
    out.port = raw.port;
    // llama-swap-style health budget: 120 s default, 15 s floor, 1 h ceiling.
    out.health_timeout_secs = raw.health_timeout_secs.unwrap_or(120).clamp(15, 3600);
    out.auto_start = raw.auto_start.unwrap_or(false);
    out.n_gpu_layers = raw.n_gpu_layers;
    out.n_ctx = raw.n_ctx;
    out.threads = raw.threads;
    out.mmproj = raw.mmproj.as_deref().map(expand_home);
    out.embedding = raw.embedding.unwrap_or(false);
    Ok(out)
}
