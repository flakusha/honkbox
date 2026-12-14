use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use super::apps::FileApps;
use super::auth::FileScope;
use super::entries::parse_entries;
use super::file::{
    FileConfig, FileCore, FileDownloads, FileJobs, FileLedger, FileLicenses, FileNsfw, FilePython,
    FileSwap, FileTools, FileVision,
};
use super::mesh;
use super::models::{CacheConfig, ModelEntryConfig};
use super::roots::{RootStages, push_unique};
use super::util::expand_home;

/// The config file's side knobs, staged out of `load` (missing file ⇒
/// defaults; the file stage never re-reads the data-dir chain).
#[derive(Debug, Default)]
pub(super) struct FileStages {
    /// `[jobs]` keys.
    pub(super) jobs: FileJobs,
    /// `[swap]` keys.
    pub(super) swap: FileSwap,
    /// `[artifacts]` keys (TASK-binary-artifact-api), resolved in `load`.
    pub(super) artifacts: Option<u64>,
    /// `[core]` keys.
    pub(super) core: FileCore,
    /// `[models] vram_budget_bytes` (NEW-5).
    pub(super) vram_budget: Option<u64>,
    /// `[[models.entry]]` bindings (REQ-2), parse-validated.
    pub(super) entries: Vec<ModelEntryConfig>,
    /// The per-slug LLM cache controls (`[[models.entry]] cache`), keyed by
    /// the entry's registry slug.
    pub(super) cache: BTreeMap<String, CacheConfig>,
    /// `[server] auth` raw value (REQ-7), validated in `load`.
    pub(super) auth: Option<String>,
    /// `[auth] api_key_env` raw value (REQ-7), validated in `load`.
    pub(super) api_key_env: Option<String>,
    /// `[server] queue_wait_secs` raw value (REQ-6), resolved in `load`.
    pub(super) queue_wait: Option<u64>,
    /// `[ledger]` keys (TASK-resource-ledger-bounded-queue), resolved in
    /// `load`.
    pub(super) ledger: FileLedger,
    /// `[mesh]` keys (TASK-mesh-client-spike), resolved in `load`.
    pub(super) mesh: mesh::FileMesh,
    /// `[tools]` keys (TASK-external-tool-registry), resolved in `load`.
    pub(super) apps: FileApps,
    pub(super) tools: FileTools,
    /// `[safety.nsfw]` keys, resolved in `load`.
    pub(super) nsfw: FileNsfw,
    /// `[python]` keys, resolved in `load`.
    pub(super) python: FilePython,
    /// `[licenses]` keys, resolved in `load`.
    pub(super) licenses: FileLicenses,
    /// `[llm]` keys (TASK-llm-moe-cache-exposure), resolved in `load`.
    pub(super) llm: super::llm::FileLlm,
    /// `[vision]` keys (opt-in remote image URLs), resolved in `load`.
    pub(super) vision: FileVision,
    /// `[downloads]` keys (provider token env-var names), resolved in `load`.
    pub(super) downloads: FileDownloads,
    /// `[auth] signed_url_secret_env` raw value (a NAME only).
    pub(super) signed_url_secret_env: Option<String>,
    /// `[auth] signed_url_ttl_secs` raw value.
    pub(super) signed_url_ttl_secs: Option<u64>,
    /// `[[auth.scopes]]` raw entries, validated in `load`.
    pub(super) scopes: Vec<FileScope>,
    /// `[auth] jwt_*` raw values, validated in `load`.
    pub(super) jwt_secret_env: Option<String>,
    pub(super) jwt_jwks_url: Option<String>,
    pub(super) jwt_issuer: Option<String>,
    pub(super) jwt_audience: Option<String>,
    pub(super) jwt_clock_skew_secs: Option<u64>,
    /// Warning-only notices for unknown/typoed `honkbox.toml` keys, rendered
    /// from the `serde_ignored` paths. `load` folds them into
    /// `LoadedConfig.warnings`; only key paths, never values.
    pub(super) unknown_keys: Vec<String>,
}

/// Read + apply the config-file stage: parse `path`'s TOML into the staged
/// roots (mutated in place) and return the file's side knobs. A missing
/// file keeps the defaults; other IO errors and bad TOML are fatal with a
/// message naming the path.
pub(super) fn stage_config_file(
    path: Option<&Path>,
    staged: &mut RootStages,
    stt_from_file: &mut bool,
    tts_from_file: &mut bool,
) -> Result<FileStages, String> {
    let mut out = FileStages::default();
    let text = match path.map(std::fs::read_to_string).transpose() {
        Ok(Some(text)) => text,
        Ok(None) => return Ok(out),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(out),
        Err(e) => {
            let display = path.unwrap_or(Path::new("<none>"));
            return Err(format!("cannot read config {}: {e}", display.display()));
        }
    };
    let display = path.unwrap_or(Path::new("<none>"));
    let de = toml::Deserializer::parse(&text)
        .map_err(|e| format!("bad config {}: {e}", display.display()))?;
    let mut ignored = BTreeSet::new();
    let file: FileConfig = serde_ignored::deserialize(de, |path| {
        ignored.insert(unknown_key_warning(display, &path));
    })
    .map_err(|e| format!("bad config {}: {e}", display.display()))?;
    out.unknown_keys = ignored.into_iter().collect();
    if let Some(dirs) = file.models.llm_dirs {
        staged.llm = dirs.iter().map(|d| expand_home(d)).collect();
    }
    if file.models.comfyui_dir.is_some() || file.models.comfyui_dirs.is_some() {
        let mut dirs = Vec::new();
        if let Some(dir) = &file.models.comfyui_dir {
            push_unique(&mut dirs, expand_home(dir));
        }
        if let Some(more) = &file.models.comfyui_dirs {
            for dir in more {
                push_unique(&mut dirs, expand_home(dir));
            }
        }
        staged.comfyui = dirs;
    }
    if let Some(dirs) = file.discovery.llm_dirs {
        staged.extra_llm = dirs.iter().map(|d| expand_home(d)).collect();
    }
    if let Some(dirs) = file.discovery.comfyui_dirs {
        staged.extra_comfyui = dirs.iter().map(|d| expand_home(d)).collect();
    }
    if let Some(dirs) = file.models.stt_dirs {
        staged.stt = dirs.iter().map(|d| expand_home(d)).collect();
        *stt_from_file = true;
    }
    if let Some(dirs) = file.models.tts_dirs {
        staged.tts = dirs.iter().map(|d| expand_home(d)).collect();
        *tts_from_file = true;
    }
    if let Some(dirs) = file.discovery.stt_dirs {
        staged.extra_stt = dirs.iter().map(|d| expand_home(d)).collect();
    }
    if let Some(dirs) = file.discovery.tts_dirs {
        staged.extra_tts = dirs.iter().map(|d| expand_home(d)).collect();
    }
    if let Some(dirs) = file.models.ocr_dirs {
        staged.ocr = dirs.iter().map(|d| expand_home(d)).collect();
    }
    if let Some(dirs) = file.discovery.ocr_dirs {
        staged.extra_ocr = dirs.iter().map(|d| expand_home(d)).collect();
    }
    out.jobs = file.jobs;
    out.swap = file.swap;
    out.artifacts = file.artifacts.max_artifact_bytes;
    out.core = file.core;
    out.auth = file.server.auth;
    out.api_key_env = file.auth.api_key_env;
    out.queue_wait = file.server.queue_wait_secs;
    out.ledger = file.ledger;
    out.mesh = file.mesh;
    out.apps = file.apps;
    out.tools = file.tools;
    out.vram_budget = file.models.vram_budget_bytes;
    out.nsfw = file.safety.nsfw;
    out.python = file.python;
    out.licenses = file.licenses;
    out.llm = file.llm;
    out.vision = file.vision;
    out.downloads = file.downloads;
    out.signed_url_secret_env = file.auth.signed_url_secret_env;
    out.signed_url_ttl_secs = file.auth.signed_url_ttl_secs;
    out.scopes = file.auth.scopes;
    out.jwt_secret_env = file.auth.jwt_secret_env;
    out.jwt_jwks_url = file.auth.jwt_jwks_url;
    out.jwt_issuer = file.auth.jwt_issuer;
    out.jwt_audience = file.auth.jwt_audience;
    out.jwt_clock_skew_secs = file.auth.jwt_clock_skew_secs;
    // The bindings + the per-slug cache knobs.
    let (entries, cache) = parse_entries(&file.models.entry)?;
    out.entries = entries;
    out.cache = cache;
    Ok(out)
}

/// Render one `serde_ignored` path as an operator-readable notice naming the
/// config file and the unknown key (`[server] queeu_wait_secs`). Only the key
/// path is included — never the value — so a secret pasted under a typoed key
/// cannot leak into `honkbox.log`.
fn unknown_key_warning(config: &Path, path: &serde_ignored::Path<'_>) -> String {
    let mut segments = Vec::new();
    collect_key_path(path, &mut segments);
    let Some((key, sections)) = segments.split_last() else {
        return format!("config {}: unknown key (ignored)", config.display());
    };
    if sections.is_empty() {
        return format!(
            "config {}: unknown top-level section/key [{key}] (ignored; check spelling)",
            config.display()
        );
    }
    format!(
        "config {}: unknown key [{}] {key} (ignored; check spelling)",
        config.display(),
        sections.join(".")
    )
}

/// Flatten a `serde_ignored::Path` into its map keys / sequence indexes;
/// `Some`/newtype wrappers carry no name and are skipped.
fn collect_key_path(path: &serde_ignored::Path<'_>, segments: &mut Vec<String>) {
    match path {
        serde_ignored::Path::Root => {}
        serde_ignored::Path::Seq { parent, index } => {
            collect_key_path(parent, segments);
            segments.push(format!("[{index}]"));
        }
        serde_ignored::Path::Map { parent, key } => {
            collect_key_path(parent, segments);
            segments.push(key.clone());
        }
        serde_ignored::Path::Some { parent }
        | serde_ignored::Path::NewtypeStruct { parent }
        | serde_ignored::Path::NewtypeVariant { parent } => collect_key_path(parent, segments),
    }
}
