use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};

use super::jobs::JobsConfig;
use super::models::ModelConfig;
use super::swap::SwapConfig;
use super::util::expand_home;

/// Resolve the VRAM budget (NEW-5): file key → env override. Pure (env as
/// args); empty or invalid env values keep the file value, matching the
/// GC/swap knobs. `None` → pills omitted (advice only, never enforced).
pub(super) fn vram_budget_settings(file: Option<u64>, env: Option<&str>) -> Option<u64> {
    let mut budget = file;
    if let Some(raw) = env
        && !raw.is_empty()
        && let Ok(bytes) = raw.parse::<u64>()
    {
        budget = Some(bytes);
    }
    budget
}

/// Append the managed download roots under `base/models` to a resolved
/// `ModelConfig`: `llm` under `models/llm`, `sd` as a `ComfyUI` base under
/// `models/sd` (its download subdir `models/sd/checkpoints` is inside it),
/// `stt` under `models/stt`, `tts` under `models/tts`, `ocr` under
/// `models/ocr`. Exact-path dedupe: the starter `stt`/`tts` dirs already
/// equal these paths.
pub(super) fn append_managed_roots(models: &mut ModelConfig, base: &Path) {
    push_unique(&mut models.llm_dirs, base.join("models/llm"));
    push_unique(&mut models.comfyui_dirs, base.join("models/sd"));
    push_unique(&mut models.stt_dirs, base.join("models/stt"));
    push_unique(&mut models.tts_dirs, base.join("models/tts"));
    push_unique(&mut models.ocr_dirs, base.join("models/ocr"));
}

/// Push `path` unless an identical entry exists (the registry scan dedupes
/// canonical paths too; this keeps config output honest).
pub(super) fn push_unique(dirs: &mut Vec<PathBuf>, path: PathBuf) {
    if !dirs.contains(&path) {
        dirs.push(path);
    }
}

/// Staged roots before the final merge: the `[models]` base plus the
/// `[discovery]` extras, each stage replaceable by its env var.
#[derive(Debug, Clone, Default)]
pub(super) struct RootStages {
    pub(super) llm: Vec<PathBuf>,
    pub(super) comfyui: Vec<PathBuf>,
    pub(super) stt: Vec<PathBuf>,
    pub(super) tts: Vec<PathBuf>,
    pub(super) ocr: Vec<PathBuf>,
    pub(super) extra_llm: Vec<PathBuf>,
    pub(super) extra_comfyui: Vec<PathBuf>,
    pub(super) extra_stt: Vec<PathBuf>,
    pub(super) extra_tts: Vec<PathBuf>,
    pub(super) extra_ocr: Vec<PathBuf>,
}

impl RootStages {
    /// Built-in defaults used when no config file is present. The starter
    /// `stt`/`tts` roots derive from the data dir instead (set in `load`).
    pub(super) fn defaults() -> Self {
        Self {
            llm: vec![expand_home("~/.cache/huggingface")],
            comfyui: vec![expand_home("~/git-ai/ai-models/Data/Models")],
            stt: Vec::new(),
            tts: Vec::new(),
            ocr: Vec::new(),
            extra_llm: Vec::new(),
            extra_comfyui: Vec::new(),
            extra_stt: Vec::new(),
            extra_tts: Vec::new(),
            extra_ocr: Vec::new(),
        }
    }

    /// Merge: base roots first, `[discovery]` extras appended (the scan
    /// dedupes equal canonical paths across roots).
    pub(super) fn merged(self, jobs: JobsConfig, swap: SwapConfig) -> ModelConfig {
        let mut llm_dirs = self.llm;
        llm_dirs.extend(self.extra_llm);
        let mut comfyui_dirs = self.comfyui;
        comfyui_dirs.extend(self.extra_comfyui);
        let mut stt_dirs = self.stt;
        stt_dirs.extend(self.extra_stt);
        let mut tts_dirs = self.tts;
        tts_dirs.extend(self.extra_tts);
        let mut ocr_dirs = self.ocr;
        ocr_dirs.extend(self.extra_ocr);
        ModelConfig {
            llm_dirs,
            comfyui_dirs,
            stt_dirs,
            tts_dirs,
            ocr_dirs,
            jobs,
            swap,
            // Resolved separately in `load` (file key + env stage).
            vram_budget_bytes: None,
            // Operator bindings staged out of the file pass (`load` fills
            // them; no env stage — structured tables have none).
            entries: Vec::new(),
            // The per-slug cache knobs, staged with the bindings.
            cache: BTreeMap::new(),
        }
    }
}

/// Env wins over file, per stage: `HONKBOX_LLM_DIRS` (path-separated via
/// `split_paths`) replaces the `[models]` `llm_dirs`; either
/// `HONKBOX_COMFYUI_DIR` or `HONKBOX_COMFYUI_DIRS` replaces the `[models]`
/// `comfyui_dir`, with the singular path first and the plural list
/// (path-separated) following it, deduped. `HONKBOX_STT_DIRS` /
/// `HONKBOX_TTS_DIRS` replace the `[models]` `stt_dirs` / `tts_dirs`, and
/// `HONKBOX_DISCOVERY_LLM_DIRS` / `HONKBOX_DISCOVERY_COMFYUI_DIRS` /
/// `HONKBOX_DISCOVERY_STT_DIRS` / `HONKBOX_DISCOVERY_TTS_DIRS` replace the
/// `[discovery]` extras; `HONKBOX_OCR_DIRS` / `HONKBOX_DISCOVERY_OCR_DIRS`
/// do the same for OCR weights. Pure (args instead of process env) so tests
/// stay thread-safe.
#[allow(clippy::too_many_arguments)]
pub(super) fn apply_env(
    mut staged: RootStages,
    llm_dirs: Option<&str>,
    comfyui_dir: Option<&str>,
    comfyui_dirs: Option<&str>,
    extra_llm_dirs: Option<&str>,
    extra_comfyui_dirs: Option<&str>,
    stt_dirs: Option<&str>,
    tts_dirs: Option<&str>,
    extra_stt_dirs: Option<&str>,
    extra_tts_dirs: Option<&str>,
    ocr_dirs: Option<&str>,
    extra_ocr_dirs: Option<&str>,
) -> RootStages {
    if let Some(v) = llm_dirs
        && !v.is_empty()
    {
        staged.llm = std::env::split_paths(v).collect();
    }
    if comfyui_dir.is_some_and(|v| !v.is_empty()) || comfyui_dirs.is_some_and(|v| !v.is_empty()) {
        let mut dirs = Vec::new();
        if let Some(v) = comfyui_dir.filter(|v| !v.is_empty()) {
            push_unique(&mut dirs, PathBuf::from(v));
        }
        if let Some(v) = comfyui_dirs.filter(|v| !v.is_empty()) {
            for path in std::env::split_paths(v) {
                push_unique(&mut dirs, path);
            }
        }
        staged.comfyui = dirs;
    }
    if let Some(v) = extra_llm_dirs
        && !v.is_empty()
    {
        staged.extra_llm = std::env::split_paths(v).collect();
    }
    if let Some(v) = extra_comfyui_dirs
        && !v.is_empty()
    {
        staged.extra_comfyui = std::env::split_paths(v).collect();
    }
    if let Some(v) = stt_dirs
        && !v.is_empty()
    {
        staged.stt = std::env::split_paths(v).collect();
    }
    if let Some(v) = tts_dirs
        && !v.is_empty()
    {
        staged.tts = std::env::split_paths(v).collect();
    }
    if let Some(v) = extra_stt_dirs
        && !v.is_empty()
    {
        staged.extra_stt = std::env::split_paths(v).collect();
    }
    if let Some(v) = extra_tts_dirs
        && !v.is_empty()
    {
        staged.extra_tts = std::env::split_paths(v).collect();
    }
    if let Some(v) = ocr_dirs
        && !v.is_empty()
    {
        staged.ocr = std::env::split_paths(v).collect();
    }
    if let Some(v) = extra_ocr_dirs
        && !v.is_empty()
    {
        staged.extra_ocr = std::env::split_paths(v).collect();
    }
    staged
}

/// Append the HF cache conventions to the LLM extra roots: `HF_HUB_CACHE`
/// itself, `$HF_HOME/hub`, then `$XDG_CACHE_HOME/huggingface/hub`. Missing
/// or empty values are ignored, duplicates collapse, and the built-in
/// `~/.cache/huggingface` default is untouched. Pure (env as args).
pub(super) fn apply_hf_env(
    mut staged: RootStages,
    hf_home: Option<&OsStr>,
    hf_hub_cache: Option<&OsStr>,
    xdg_cache_home: Option<&OsStr>,
) -> RootStages {
    if let Some(v) = hf_hub_cache.filter(|v| !v.is_empty()) {
        push_unique(&mut staged.extra_llm, PathBuf::from(v));
    }
    if let Some(v) = hf_home.filter(|v| !v.is_empty()) {
        push_unique(&mut staged.extra_llm, PathBuf::from(v).join("hub"));
    }
    if let Some(v) = xdg_cache_home.filter(|v| !v.is_empty()) {
        push_unique(
            &mut staged.extra_llm,
            PathBuf::from(v).join("huggingface/hub"),
        );
    }
    staged
}
