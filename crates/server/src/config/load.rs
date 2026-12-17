use std::path::PathBuf;

use super::apps::{ManagedAppsConfig, managed_apps_config};
use super::auth::{AuthConfig, AuthFactsConfig, auth_settings};
use super::core::{
    DATA_DIR_ENV, ExternalToolsConfig, ServerConfig, artifact_settings, finalize_data_dir,
    resolve_data_dir, resolve_tools, server_settings,
};
use super::downloads::{DownloadsConfig, downloads_settings};
use super::jobs::gc_settings;
use super::ledger::{LedgerSettings, ledger_settings};
use super::llm::{LlmSettings, llm_settings};
use super::mesh;
use super::models::{Config, ModelConfig, resolve_licenses};
use super::python::{PythonConfig, resolve_python};
use super::roots::{
    RootStages, append_managed_roots, apply_env, apply_hf_env, vram_budget_settings,
};
use super::safety::{NsfwConfig, resolve_nsfw};
use super::staging::{FileStages, stage_config_file};
use super::swap::swap_settings;
use super::vision::{VisionConfig, resolve_vision};

/// Load result: model/job/swap/server config plus the final data dir (after
/// the `[core] data_dir` refinement).
#[derive(Debug)]
pub struct LoadedConfig {
    /// Model roots + `[jobs]` + `[swap]` settings.
    pub models: ModelConfig,
    /// Auth settings (REQ-7): `[server] auth` + `[auth] api_key_env` name.
    pub auth: AuthConfig,
    /// `[auth]` signed-URL + scoped-key facts (names only, no secret values).
    pub auth_facts: AuthFactsConfig,
    /// `[server]` serving knobs (REQ-6 admission-queue bound).
    pub server: ServerConfig,
    /// `[ledger]` resource-ledger settings (bounded per-kind admission
    /// queues + capacity budgets, TASK-resource-ledger-bounded-queue).
    pub ledger: LedgerSettings,
    /// `[artifacts] max_artifact_bytes`: the total size cap for ONE stored
    /// binary artifact (TASK-binary-artifact-api).
    pub artifact_max_bytes: u64,
    /// `[mesh]` upstream proxy config (TASK-mesh-client-spike): off by
    /// default; bearer tokens are redacted in `Debug` (which this struct
    /// derives).
    pub mesh: mesh::MeshConfig,
    /// `[apps]` managed CLI app declarations (off by default).
    pub apps: ManagedAppsConfig,
    /// `[tools]` external-engine discovery settings.
    pub tools: ExternalToolsConfig,
    /// `[safety.nsfw]` resolved gate facts.
    pub nsfw: NsfwConfig,
    /// `[python]` resolved sidecar settings.
    pub python: PythonConfig,
    /// `[licenses]` resolved serving-gate knobs.
    pub licenses: Config,
    /// `[llm]` settings (TASK-llm-moe-cache-exposure): the `MoE` expert-cache
    /// knobs, config-only (no request override).
    pub llm: LlmSettings,
    /// `[vision]` opt-in remote-image settings (file-only, default off).
    pub vision: VisionConfig,
    /// `[downloads]` default provider token env-var names.
    pub downloads: DownloadsConfig,
    /// Final data dir; `None` only when no absolute base can be derived.
    pub data_dir: Option<PathBuf>,
    /// Non-fatal config notices (invalid values that kept a previous stage):
    /// collected because `load` runs before `logging::init`, so the caller
    /// emits them (via `tracing::warn!`) right after installing the
    /// subscriber — that way they land in `honkbox.log`, not the void.
    pub warnings: Vec<String>,
}

#[allow(clippy::too_many_lines)] // one stage per knob, by design
pub fn load(
    config_path: Option<PathBuf>,
    cli_dir: Option<PathBuf>,
) -> Result<LoadedConfig, String> {
    let env_dir = std::env::var_os(DATA_DIR_ENV);
    let located = resolve_data_dir(
        cli_dir.clone(),
        env_dir.clone(),
        std::env::var_os("XDG_STATE_HOME"),
        std::env::var_os("HOME"),
    );
    let path = config_path.or_else(|| located.as_ref().map(|d| d.join("honkbox.toml")));
    // Ash pipelines persist their Vulkan pipeline cache under the data dir,
    // keyed by driver UUID (`honkbox_ash_backend::pipeline_cache`).
    #[cfg(any(
        feature = "ash-sd",
        feature = "ash-llm",
        feature = "ash-stt",
        feature = "ash-tts"
    ))]
    if let Some(dir) = &located {
        honkbox_ash_backend::pipeline_cache::set_directory(dir.join("ash").join("pipeline-cache"));
    }
    let mut staged = RootStages::defaults();
    let mut stt_from_file = false;
    let mut tts_from_file = false;
    let FileStages {
        jobs: file_jobs,
        swap: file_swap,
        core: file_core,
        vram_budget,
        entries,
        cache,
        auth,
        api_key_env,
        signed_url_secret_env,
        signed_url_ttl_secs,
        scopes,
        jwt_secret_env,
        jwt_jwks_url,
        jwt_issuer,
        jwt_audience,
        jwt_clock_skew_secs,
        queue_wait: queue_wait_file,
        ledger: file_ledger,
        artifacts: artifact_cap_file,
        mesh: file_mesh,
        apps: file_apps,
        tools: file_tools,
        nsfw: file_nsfw,
        python: file_python,
        licenses: file_licenses,
        llm: file_llm,
        vision: file_vision,
        downloads: file_downloads,
        unknown_keys: file_unknown_keys,
    } = stage_config_file(
        path.as_deref(),
        &mut staged,
        &mut stt_from_file,
        &mut tts_from_file,
    )?;
    // Non-fatal notices for the caller to emit after `logging::init`.
    // Unknown/typoed file keys lead the list: they are the operator's
    // first hint that a knob never took effect.
    let mut warnings: Vec<String> = file_unknown_keys;
    let data_dir = finalize_data_dir(cli_dir, env_dir, &file_core, located, &mut warnings);
    // Starter model dirs derive from the final data dir (rebasing here keeps
    // a file-refined `[core] data_dir` authoritative for them too); explicit
    // `[models] stt_dirs`/`tts_dirs` file keys win over the derived starters.
    if let Some(base) = &data_dir {
        if !stt_from_file {
            staged.stt = vec![base.join("models/stt")];
        }
        if !tts_from_file {
            staged.tts = vec![base.join("models/tts")];
        }
    }
    let jobs = gc_settings(
        &file_jobs,
        std::env::var("HONKBOX_GC_TTL").ok().as_deref(),
        std::env::var("HONKBOX_GC_MAX_BYTES").ok().as_deref(),
    );
    let swap = swap_settings(
        &file_swap,
        std::env::var("HONKBOX_SWAP_LLM_TTL").ok().as_deref(),
        std::env::var("HONKBOX_SWAP_LLM_MAX_LOADED").ok().as_deref(),
        std::env::var("HONKBOX_SWAP_MAX_TTL").ok().as_deref(),
        std::env::var("HONKBOX_SWAP_PIN").ok().as_deref(),
        std::env::var("HONKBOX_SWAP_MAX_RESIDENT_BYTES")
            .ok()
            .as_deref(),
        std::env::var("HONKBOX_SWAP_PREFIX_LAYOUT_DIAG")
            .ok()
            .as_deref(),
    );
    // `[models] vram_budget_bytes` (NEW-5): env wins over the file key.
    let vram_budget = vram_budget_settings(
        vram_budget,
        std::env::var("HONKBOX_VRAM_BUDGET").ok().as_deref(),
    );
    let staged = apply_env(
        staged,
        std::env::var("HONKBOX_LLM_DIRS").ok().as_deref(),
        std::env::var("HONKBOX_COMFYUI_DIR").ok().as_deref(),
        std::env::var("HONKBOX_COMFYUI_DIRS").ok().as_deref(),
        std::env::var("HONKBOX_DISCOVERY_LLM_DIRS").ok().as_deref(),
        std::env::var("HONKBOX_DISCOVERY_COMFYUI_DIRS")
            .ok()
            .as_deref(),
        std::env::var("HONKBOX_STT_DIRS").ok().as_deref(),
        std::env::var("HONKBOX_TTS_DIRS").ok().as_deref(),
        std::env::var("HONKBOX_DISCOVERY_STT_DIRS").ok().as_deref(),
        std::env::var("HONKBOX_DISCOVERY_TTS_DIRS").ok().as_deref(),
        std::env::var("HONKBOX_OCR_DIRS").ok().as_deref(),
        std::env::var("HONKBOX_DISCOVERY_OCR_DIRS").ok().as_deref(),
    );
    let staged = apply_hf_env(
        staged,
        std::env::var_os("HF_HOME").as_deref(),
        std::env::var_os("HF_HUB_CACHE").as_deref(),
        std::env::var_os("XDG_CACHE_HOME").as_deref(),
    );
    let mut models = staged.merged(jobs, swap);
    models.vram_budget_bytes = vram_budget;
    models.entries = entries;
    models.cache = cache;
    // Managed download roots (NEW-4): `<data_dir>/models/{llm,sd,stt,tts}`
    // stay part of the scan no matter what file/env configured, so a
    // completed download shows up in `GET /v1/models` after the rescan
    // (exact-path dedupe keeps the starter dirs from doubling up).
    if let Some(base) = &data_dir {
        append_managed_roots(&mut models, base);
    }
    let display = path
        .as_deref()
        .map_or_else(|| "<none>".to_owned(), |p| p.display().to_string());
    let nsfw = resolve_nsfw(&file_nsfw, &display)?;
    let python = resolve_python(&file_python, data_dir.as_deref());
    let licenses = resolve_licenses(
        file_licenses.territory.as_deref(),
        file_licenses.commercial,
        file_licenses.enforce,
        std::env::var("HONKBOX_LICENSES_TERRITORY").ok().as_deref(),
        std::env::var("HONKBOX_LICENSES_COMMERCIAL").ok().as_deref(),
        std::env::var("HONKBOX_LICENSES_ENFORCE").ok().as_deref(),
        &mut warnings,
    );
    let prefix_kv_env = std::env::var("HONKBOX_LLM_PREFIX_KV_REUSE").ok();
    let file_spec_decode = file_llm.spec_decode.clone();
    let mut llm = llm_settings(
        file_llm,
        std::env::var("HONKBOX_LLM_MOE_CACHE_MIB").ok().as_deref(),
        std::env::var("HONKBOX_LLM_MOE_CACHE_CPU_SHARE")
            .ok()
            .as_deref(),
        std::env::var("HONKBOX_LLM_KV_CACHE_QUANT").ok().as_deref(),
        &mut warnings,
    )?;
    match prefix_kv_env.as_deref() {
        Some("true" | "1") => llm.prefix_kv_reuse = true,
        Some("false" | "0") => llm.prefix_kv_reuse = false,
        Some("") | None => {}
        Some(other) => warnings.push(format!(
            "[llm] ignoring invalid HONKBOX_LLM_PREFIX_KV_REUSE {other:?}: not a bool"
        )),
    }
    llm.spec_decode = super::llm::spec_settings(
        file_spec_decode,
        super::llm::SpecEnv {
            env_type: std::env::var("HONKBOX_LLM_SPEC_TYPE").ok(),
            env_n_draft_max: std::env::var("HONKBOX_LLM_SPEC_N_DRAFT_MAX").ok(),
            env_n_min: std::env::var("HONKBOX_LLM_SPEC_N_MIN").ok(),
            env_p_min: std::env::var("HONKBOX_LLM_SPEC_P_MIN").ok(),
            env_draft_model: std::env::var("HONKBOX_LLM_SPEC_DRAFT_MODEL").ok(),
        },
        &mut warnings,
    )?;
    let (auth, auth_facts) = auth_settings(
        auth.as_deref(),
        api_key_env.as_deref(),
        signed_url_secret_env.as_deref(),
        signed_url_ttl_secs,
        &scopes,
        jwt_secret_env.as_deref(),
        jwt_jwks_url.as_deref(),
        jwt_issuer.as_deref(),
        jwt_audience.as_deref(),
        jwt_clock_skew_secs,
        &display,
    )?;
    let server = server_settings(
        queue_wait_file,
        std::env::var("HONKBOX_QUEUE_WAIT_SECS").ok().as_deref(),
    );
    let ledger = ledger_settings(
        &file_ledger,
        std::env::var("HONKBOX_LEDGER_GPU_SLOTS").ok().as_deref(),
        std::env::var("HONKBOX_LEDGER_VRAM_BUDGET").ok().as_deref(),
        std::env::var("HONKBOX_LEDGER_RAM_BUDGET").ok().as_deref(),
        std::env::var("HONKBOX_LEDGER_CPU_THREADS").ok().as_deref(),
        std::env::var("HONKBOX_LEDGER_OOM_HEADROOM").ok().as_deref(),
        std::env::var("HONKBOX_LEDGER_QUEUE_CAP").ok().as_deref(),
    )?;
    let artifact_max_bytes = artifact_settings(
        artifact_cap_file,
        std::env::var("HONKBOX_ARTIFACT_MAX_BYTES").ok().as_deref(),
        &mut warnings,
    );
    let mesh = mesh::MeshConfig::resolve(&file_mesh)?;
    let tools = resolve_tools(file_tools);
    let mut apps = managed_apps_config(file_apps)?;
    // Managed llama-server env overrides (design 1.3): invalid env keeps the file value.
    {
        let ls = &mut apps.llama_server;
        if let Ok(v) = std::env::var("HONKBOX_LLAMA_SERVER")
            && !v.is_empty()
        {
            ls.binary = Some(PathBuf::from(v));
        }
        for (name, slot) in [
            ("HONKBOX_LLAMA_SERVER_N_GPU_LAYERS", &mut ls.n_gpu_layers),
            ("HONKBOX_LLAMA_SERVER_CTX_SIZE", &mut ls.n_ctx),
            ("HONKBOX_LLAMA_SERVER_THREADS", &mut ls.threads),
        ] {
            if let Ok(v) = std::env::var(name)
                && !v.is_empty()
            {
                match v.parse::<u32>() {
                    Ok(n) => *slot = Some(n),
                    Err(_) => warnings.push(format!(
                        "[apps.llama_server] ignoring invalid {name} {v:?}: not a u32"
                    )),
                }
            }
        }
        if let Ok(v) = std::env::var("HONKBOX_LLAMA_SERVER_MMPROJ")
            && !v.is_empty()
        {
            ls.mmproj = Some(PathBuf::from(v));
        }
        match std::env::var("HONKBOX_LLAMA_SERVER_AUTO_START").ok().as_deref() {
            Some("true" | "1") => ls.auto_start = true,
            Some("false" | "0") => ls.auto_start = false,
            Some("") | None => {}
            Some(other) => warnings.push(format!("[apps.llama_server] ignoring invalid HONKBOX_LLAMA_SERVER_AUTO_START {other:?}: not a bool")),
        }
    }
    let vision = resolve_vision(&file_vision);
    let downloads = downloads_settings(
        &file_downloads,
        std::env::var("HONKBOX_DOWNLOADS_HF_TOKEN_ENV")
            .ok()
            .as_deref(),
        std::env::var("HONKBOX_DOWNLOADS_CIVITAI_TOKEN_ENV")
            .ok()
            .as_deref(),
        std::env::var("HONKBOX_DOWNLOADS_GITHUB_TOKEN_ENV")
            .ok()
            .as_deref(),
        std::env::var("HONKBOX_DOWNLOADS_MODELSCOPE_TOKEN_ENV")
            .ok()
            .as_deref(),
        std::env::var("HONKBOX_DOWNLOADS_ZENODO_TOKEN_ENV")
            .ok()
            .as_deref(),
    )?;
    Ok(LoadedConfig {
        models,
        auth,
        auth_facts,
        server,
        ledger,
        artifact_max_bytes,
        mesh,
        apps,
        tools,
        nsfw,
        python,
        licenses,
        llm,
        vision,
        downloads,
        data_dir,
        warnings,
    })
}
