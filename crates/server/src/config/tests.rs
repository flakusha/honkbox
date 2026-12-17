use super::*;

#[test]
fn defaults_and_env_precedence() {
    let home = home::home_dir().expect("test needs $HOME");
    let cfg = RootStages::defaults().merged(JobsConfig::default(), SwapConfig::default());
    assert_eq!(cfg.llm_dirs, vec![home.join(".cache/huggingface")]);
    assert_eq!(
        cfg.comfyui_dirs,
        vec![home.join("git-ai/ai-models/Data/Models")]
    );
    // Starter audio roots derive from the data dir, not from `$HOME`.
    assert_eq!(cfg.stt_dirs, Vec::<PathBuf>::new());
    assert_eq!(cfg.tts_dirs, Vec::<PathBuf>::new());
    assert_eq!(cfg.ocr_dirs, Vec::<PathBuf>::new());

    let staged = apply_env(
        RootStages::defaults(),
        Some("/tmp/honkbox-a:/tmp/honkbox-b"),
        Some("/tmp/honkbox-comfy"),
        Some(""),
        Some(""),
        Some(""),
        Some("/tmp/honkbox-stt:/tmp/honkbox-stt2"),
        Some("/tmp/honkbox-tts"),
        Some(""),
        Some(""),
        Some("/tmp/honkbox-ocr"),
        Some(""),
    );
    let over = staged
        .clone()
        .merged(JobsConfig::default(), SwapConfig::default());
    assert_eq!(
        over.llm_dirs,
        vec![
            PathBuf::from("/tmp/honkbox-a"),
            PathBuf::from("/tmp/honkbox-b")
        ]
    );
    assert_eq!(over.comfyui_dirs, vec![PathBuf::from("/tmp/honkbox-comfy")]);
    assert_eq!(
        over.stt_dirs,
        vec![
            PathBuf::from("/tmp/honkbox-stt"),
            PathBuf::from("/tmp/honkbox-stt2")
        ]
    );
    assert_eq!(over.tts_dirs, vec![PathBuf::from("/tmp/honkbox-tts")]);
    assert_eq!(over.ocr_dirs, vec![PathBuf::from("/tmp/honkbox-ocr")]);

    // Empty values keep the file/default values.
    let kept = apply_env(
        staged,
        Some(""),
        Some(""),
        Some(""),
        Some(""),
        Some(""),
        Some(""),
        Some(""),
        Some(""),
        Some(""),
        Some(""),
        Some(""),
    )
    .merged(JobsConfig::default(), SwapConfig::default());
    assert_eq!(kept.llm_dirs, over.llm_dirs);
    assert_eq!(kept.comfyui_dirs, over.comfyui_dirs);
    assert_eq!(kept.stt_dirs, over.stt_dirs);
    assert_eq!(kept.tts_dirs, over.tts_dirs);
    assert_eq!(kept.ocr_dirs, over.ocr_dirs);

    // A missing file loads (defaults + ambient env), never errors.
    load(
        Some(PathBuf::from("/nonexistent-honkbox-config.toml")),
        None,
    )
    .expect("missing config file loads");
}

#[test]
fn openscad_path_defaults_none_and_reaches_probe_config() {
    let defaults: FileTools = toml::from_str("").expect("empty tools config");
    assert_eq!(defaults.openscad_path, None);
    assert_eq!(
        honkbox_external_tools::Config::default().openscad_path,
        None
    );

    let file: FileTools =
        toml::from_str("openscad_path = \"~/bin/openscad\"\n").expect("openscad tools config");
    let expected = expand_home(file.openscad_path.as_deref().expect("configured path"));
    let config = ExternalToolsConfig {
        blender_path: file.blender_path.map(|path| expand_home(&path)),
        openscad_path: file.openscad_path.map(|path| expand_home(&path)),
        materialmaker_path: file.materialmaker_path.map(|path| expand_home(&path)),
        sbsrender_path: file.sbsrender_path.map(|path| expand_home(&path)),
        comfyui_url: file.comfyui_url,
        llama_server_url: file.llama_server_url,
        tesseract_path: file.tesseract_path.map(|path| expand_home(&path)),
        imagemagick_path: file.imagemagick_path.map(|path| expand_home(&path)),
        tessdata_dir: file.tessdata_dir.map(|path| expand_home(&path)),
        timeout: Duration::from_secs(file.timeout_secs.unwrap_or(5).clamp(1, 3600)),
    };
    assert_eq!(config.into_probe_config().openscad_path, Some(expected));
}

/// The `Tesseract` keys are file-only, default to unset (PATH lookup and
/// the conventional tessdata locations) and reach the discovery crate with
/// `~` expanded.
#[test]
fn tesseract_paths_default_unset_and_reach_the_probe_config() {
    let defaults: FileTools = toml::from_str("").expect("empty tools config");
    assert_eq!(defaults.tesseract_path, None);
    assert_eq!(defaults.tessdata_dir, None);
    let unset = honkbox_external_tools::Config::default();
    assert_eq!(unset.tesseract_path, None);
    assert_eq!(unset.tessdata_dir, None);

    let file: FileTools =
        toml::from_str("tesseract_path = \"~/bin/tesseract\"\ntessdata_dir = \"~/tessdata\"\n")
            .expect("tesseract tools config");
    let probe = super::core::resolve_tools(file).into_probe_config();
    let home = home::home_dir().expect("test needs $HOME");
    assert_eq!(probe.tesseract_path, Some(home.join("bin/tesseract")));
    assert_eq!(probe.tessdata_dir, Some(home.join("tessdata")));
}

/// Resolution chain: flag > env > XDG default (empty/relative treated as
/// unset) > `$HOME/.local/state/honkbox`; missing everything → `None`.
#[test]
fn resolve_data_dir_precedence() {
    let flag = || Some(PathBuf::from("/flag-dir"));
    let env = || Some("/env-dir".into());
    let xdg = || Some("/xdg-state".into());
    let home = || Some("/home/u".into());
    // Flag wins over everything, even malformed lower stages.
    assert_eq!(
        resolve_data_dir(flag(), env(), xdg(), home()),
        Some(PathBuf::from("/flag-dir"))
    );
    assert_eq!(
        resolve_data_dir(None, env(), xdg(), home()),
        Some(PathBuf::from("/env-dir"))
    );
    // XDG default with the env unset (relative XDG counts as unset).
    assert_eq!(
        resolve_data_dir(None, None, xdg(), home()),
        Some(PathBuf::from("/xdg-state/honkbox"))
    );
    assert_eq!(
        resolve_data_dir(None, None, Some("relative/xdg".into()), home()),
        Some(PathBuf::from("/home/u/.local/state/honkbox"))
    );
    assert_eq!(
        resolve_data_dir(None, None, Some(String::new().into()), home()),
        Some(PathBuf::from("/home/u/.local/state/honkbox"))
    );
    assert_eq!(
        resolve_data_dir(None, None, None, home()),
        Some(PathBuf::from("/home/u/.local/state/honkbox"))
    );
    // A relative HONKBOX_DATA_DIR counts as unset (falls through to XDG).
    assert_eq!(
        resolve_data_dir(None, Some("rel/dir".into()), xdg(), home()),
        Some(PathBuf::from("/xdg-state/honkbox"))
    );
    // Nothing resolvable → no data dir.
    assert_eq!(resolve_data_dir(None, None, None, None), None);
    assert_eq!(
        resolve_data_dir(None, None, None, Some(String::new().into())),
        None
    );
}

#[test]
fn discovery_extras_append_per_stage() {
    // Discovery extras are a separate stage: base env does not touch them.
    let merged = apply_env(
        RootStages {
            extra_llm: vec![PathBuf::from("/tmp/extra-llm")],
            extra_comfyui: vec![PathBuf::from("/tmp/extra-comfy")],
            extra_ocr: vec![PathBuf::from("/tmp/extra-ocr")],
            ..RootStages::default()
        },
        Some("/tmp/base-llm"),
        Some("/tmp/base-comfy"),
        Some(""),
        Some(""),
        Some("/tmp/replacement-comfy:/tmp/second-comfy"),
        Some(""),
        Some(""),
        Some("/tmp/replacement-stt"),
        Some("/tmp/replacement-tts"),
        Some(""),
        Some("/tmp/replacement-ocr"),
    )
    .merged(JobsConfig::default(), SwapConfig::default());
    assert_eq!(
        merged.llm_dirs,
        vec![
            PathBuf::from("/tmp/base-llm"),
            PathBuf::from("/tmp/extra-llm")
        ]
    );
    assert_eq!(
        merged.comfyui_dirs,
        vec![
            PathBuf::from("/tmp/base-comfy"),
            PathBuf::from("/tmp/replacement-comfy"),
            PathBuf::from("/tmp/second-comfy"),
        ]
    );
    // Audio stages behave the same: extras replace, base env does not touch them.
    assert_eq!(merged.stt_dirs, vec![PathBuf::from("/tmp/replacement-stt")]);
    assert_eq!(merged.tts_dirs, vec![PathBuf::from("/tmp/replacement-tts")]);
    assert_eq!(merged.ocr_dirs, vec![PathBuf::from("/tmp/replacement-ocr")]);
}

#[test]
fn discovery_table_appends_to_models() {
    let base = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-discovery-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).expect("test dir");
    let path = base.join("honkbox.toml");
    std::fs::write(
        &path,
        "[models]\ncomfyui_dir = \"/tmp/base-comfy\"\nstt_dirs = [\"/tmp/base-stt\"]\nocr_dirs = [\"/tmp/base-ocr\"]\n\n[discovery]\nllm_dirs = [\"/tmp/extra-llm\"]\ncomfyui_dirs = [\"/tmp/extra-comfy\"]\nstt_dirs = [\"/tmp/extra-stt\"]\ntts_dirs = [\"/tmp/extra-tts\"]\nocr_dirs = [\"/tmp/extra-ocr\"]\n",
    )
    .expect("write config");
    let cfg = load(Some(path), None).expect("load config").models;
    std::fs::remove_dir_all(&base).ok();
    // `contains` keeps the test robust against ambient HONKBOX_* env.
    assert!(cfg.llm_dirs.contains(&PathBuf::from("/tmp/extra-llm")));
    assert!(
        cfg.comfyui_dirs
            .contains(&PathBuf::from("/tmp/extra-comfy"))
    );
    assert!(cfg.stt_dirs.contains(&PathBuf::from("/tmp/base-stt")));
    assert!(cfg.stt_dirs.contains(&PathBuf::from("/tmp/extra-stt")));
    assert!(cfg.tts_dirs.contains(&PathBuf::from("/tmp/extra-tts")));
    assert!(cfg.ocr_dirs.contains(&PathBuf::from("/tmp/base-ocr")));
    assert!(cfg.ocr_dirs.contains(&PathBuf::from("/tmp/extra-ocr")));
}

#[test]
fn models_comfyui_dirs_merge_with_singular() {
    let base = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-comfy-dirs-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).expect("test dir");
    let path = base.join("honkbox.toml");
    std::fs::write(
        &path,
        "[models]\ncomfyui_dir = \"/tmp/one\"\ncomfyui_dirs = [\"/tmp/two\", \"/tmp/one\", \"/tmp/three\"]\n",
    )
    .expect("write config");
    let mut staged = RootStages::defaults();
    let mut stt_from_file = false;
    let mut tts_from_file = false;
    stage_config_file(
        Some(&path),
        &mut staged,
        &mut stt_from_file,
        &mut tts_from_file,
    )
    .expect("stage config");
    assert_eq!(
        staged.comfyui,
        vec![
            PathBuf::from("/tmp/one"),
            PathBuf::from("/tmp/two"),
            PathBuf::from("/tmp/three"),
        ]
    );
    // Neither key present leaves the built-in default alone.
    std::fs::write(&path, "[models]\n").expect("write config");
    let mut kept = RootStages::defaults();
    stage_config_file(
        Some(&path),
        &mut kept,
        &mut stt_from_file,
        &mut tts_from_file,
    )
    .expect("stage config");
    std::fs::remove_dir_all(&base).ok();
    assert_eq!(kept.comfyui, RootStages::defaults().comfyui);
}

#[test]
fn comfyui_dirs_env_joins_legacy_singular() {
    let staged = apply_env(
        RootStages::defaults(),
        Some(""),
        Some("/tmp/legacy-comfy"),
        Some("/tmp/a:/tmp/b:/tmp/legacy-comfy"),
        Some(""),
        Some(""),
        Some(""),
        Some(""),
        Some(""),
        Some(""),
        Some(""),
        Some(""),
    );
    assert_eq!(
        staged.comfyui,
        vec![
            PathBuf::from("/tmp/legacy-comfy"),
            PathBuf::from("/tmp/a"),
            PathBuf::from("/tmp/b"),
        ]
    );
    // Both env vars absent keep the default base root.
    let kept = apply_env(
        RootStages::defaults(),
        Some(""),
        None,
        None,
        Some(""),
        Some(""),
        Some(""),
        Some(""),
        Some(""),
        Some(""),
        Some(""),
        Some(""),
    );
    assert_eq!(kept.comfyui, RootStages::defaults().comfyui);

    // Empty strings for both comfyui env vars are treated as unset.
    let empty = apply_env(
        RootStages::defaults(),
        Some(""),
        Some(""),
        Some(""),
        Some(""),
        Some(""),
        Some(""),
        Some(""),
        Some(""),
        Some(""),
        Some(""),
        Some(""),
    );
    assert_eq!(empty.comfyui, RootStages::defaults().comfyui);
}

#[test]
fn hf_env_roots_append_and_dedupe() {
    let staged = apply_hf_env(
        RootStages::defaults(),
        Some(OsStr::new("/hf/home")),
        Some(OsStr::new("/hf/home/hub")),
        Some(OsStr::new("/xdg/cache")),
    );
    assert_eq!(
        staged.extra_llm,
        vec![
            PathBuf::from("/hf/home/hub"),
            PathBuf::from("/xdg/cache/huggingface/hub"),
        ]
    );
    assert_eq!(staged.llm, RootStages::defaults().llm);
    // Empty/missing values contribute nothing.
    let empty = apply_hf_env(
        RootStages::defaults(),
        Some(OsStr::new("")),
        None,
        Some(OsStr::new("")),
    );
    assert_eq!(empty.extra_llm, Vec::<PathBuf>::new());
}

/// The `[core] data_dir` file key refines the default and relocates the
/// starter model dirs; a relative file key is ignored (treated unset).
#[test]
fn file_core_data_dir_refines() {
    let base = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-core-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let dir = base.join("my-state");
    std::fs::create_dir_all(&dir).expect("test dir");
    let path = dir.join("honkbox.toml");
    std::fs::write(
        &path,
        format!("[core]\ndata_dir = {:?}\n", dir.join("other").display()),
    )
    .expect("write config");
    let loaded = load(Some(path), None).expect("load config");
    assert_eq!(loaded.data_dir, Some(dir.join("other")));
    assert_eq!(loaded.models.stt_dirs, vec![dir.join("other/models/stt")]);
    assert_eq!(loaded.models.tts_dirs, vec![dir.join("other/models/tts")]);

    // Flag beats the file key.
    let path = dir.join("honkbox.toml");
    let loaded = load(Some(path.clone()), Some(dir.join("flag"))).expect("load config");
    assert_eq!(loaded.data_dir, Some(dir.join("flag")));
    assert_eq!(loaded.models.stt_dirs, vec![dir.join("flag/models/stt")]);

    // Relative file key is ignored → falls back to the located default
    // (temp dir = absolute XDG-ish default for this test).
    std::fs::write(&path, "[core]\ndata_dir = \"relative/dir\"\n").expect("write config");
    let loaded = load(Some(path), None).expect("load config");
    assert_ne!(loaded.data_dir, Some(PathBuf::from("relative/dir")));

    // No explicit data dir: the located default (XDG/HOME) still holds
    // even with an explicit config path; the file key cannot make it None.
    let path = base.join("plain.toml");
    std::fs::write(&path, "[models]\n").expect("write config");
    let loaded = load(Some(path), None).expect("load config");
    assert_eq!(
        loaded.data_dir,
        resolve_data_dir(
            None,
            std::env::var_os(DATA_DIR_ENV),
            std::env::var_os("XDG_STATE_HOME"),
            std::env::var_os("HOME")
        )
    );
    std::fs::remove_dir_all(&base).ok();
}

/// VRAM budget: defaults (unset) → `[models] vram_budget_bytes` →
/// `HONKBOX_VRAM_BUDGET` (bytes); empty/invalid env keeps the file
/// value (pure helper — same contract as the GC/swap knobs).
#[test]
fn vram_budget_precedence() {
    // Defaults: unset.
    assert_eq!(vram_budget_settings(None, None), None);
    // File key alone.
    assert_eq!(
        vram_budget_settings(Some(8_000_000_000), None),
        Some(8_000_000_000)
    );
    // Env wins over the file.
    assert_eq!(
        vram_budget_settings(Some(8_000_000_000), Some("4294967296")),
        Some(4_294_967_296)
    );
    // Env alone (no file key).
    assert_eq!(vram_budget_settings(None, Some("1024")), Some(1024));
    // Empty env keeps the file value; invalid env keeps it too.
    assert_eq!(
        vram_budget_settings(Some(8_000_000_000), Some("")),
        Some(8_000_000_000)
    );
    assert_eq!(
        vram_budget_settings(Some(8_000_000_000), Some("not-a-number")),
        Some(8_000_000_000)
    );
    // Empty/invalid env with no file key stays unset.
    assert_eq!(vram_budget_settings(None, Some("")), None);
    assert_eq!(vram_budget_settings(None, Some("nope")), None);
    // `load` actually wires the file key through (no env in this
    // process's test env unless a sibling test leaked it).
    let base = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-vram-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).expect("test dir");
    let path = base.join("honkbox.toml");
    std::fs::write(&path, "[models]\nvram_budget_bytes = 8_000_000_000\n").expect("write");
    let loaded = load(Some(path), Some(base.clone())).expect("load config");
    if std::env::var("HONKBOX_VRAM_BUDGET").is_err() {
        assert_eq!(loaded.models.vram_budget_bytes, Some(8_000_000_000));
    }
    std::fs::remove_dir_all(&base).ok();
}

/// Managed download roots (NEW-4): `<data_dir>/models/{llm,sd,stt,tts}`
/// are appended to whatever file/env configured (exact-path dedupe keeps
/// the starter audio dirs from doubling up); no data dir → no managed
/// roots.
#[test]
fn managed_download_roots_appended() {
    let base = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-managed-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).expect("test dir");
    let path = base.join("honkbox.toml");
    std::fs::write(
        &path,
        "[models]\nllm_dirs = [\"/custom/llm\"]\n\n[discovery]\ncomfyui_dirs = [\"/extra/comfy\"]\n",
    )
    .expect("write config");
    let cfg = load(Some(path), Some(base.clone()))
        .expect("load config")
        .models;
    // Custom roots survive; the managed roots ride along after them.
    assert!(cfg.llm_dirs.contains(&PathBuf::from("/custom/llm")));
    assert!(cfg.llm_dirs.contains(&base.join("models/llm")));
    assert!(cfg.comfyui_dirs.contains(&PathBuf::from("/extra/comfy")));
    assert!(cfg.comfyui_dirs.contains(&base.join("models/sd")));
    // The starter audio roots ARE the managed roots (deduped).
    assert_eq!(cfg.stt_dirs, vec![base.join("models/stt")]);
    assert_eq!(cfg.tts_dirs, vec![base.join("models/tts")]);

    // No explicit data dir: the located XDG default is still the data
    // dir, so exactly its managed root is the one appended.
    let plain = base.join("plain.toml");
    std::fs::write(&plain, "[models]\n").expect("write config");
    let cfg = load(Some(plain), None).expect("load config").models;
    let resolved = resolve_data_dir(
        None,
        std::env::var_os(DATA_DIR_ENV),
        std::env::var_os("XDG_STATE_HOME"),
        std::env::var_os("HOME"),
    );
    let managed = cfg
        .llm_dirs
        .iter()
        .filter(|d| d.ends_with("models/llm"))
        .count();
    if let Some(base) = resolved {
        assert_eq!(managed, 1);
        assert!(cfg.llm_dirs.contains(&base.join("models/llm")));
    } else {
        assert_eq!(managed, 0);
    }
    std::fs::remove_dir_all(&base).ok();
}

/// GC settings: defaults, then `[jobs]` keys, then env overrides win.
#[test]
fn gc_settings_precedence() {
    // Defaults.
    let d = gc_settings(&FileJobs::default(), None, None);
    assert_eq!(d.gc_ttl, DEFAULT_GC_TTL);
    assert_eq!(d.gc_max_bytes, DEFAULT_GC_MAX_BYTES);
    // File keys.
    let f = gc_settings(
        &FileJobs {
            gc_ttl: Some(3600),
            gc_max_bytes: Some(1000),
        },
        None,
        None,
    );
    assert_eq!(f.gc_ttl, Duration::from_secs(3600));
    assert_eq!(f.gc_max_bytes, 1000);
    // Env wins over file; empty env keeps the file value.
    let e = gc_settings(&e_file(), Some("60"), Some("7"));
    assert_eq!(e.gc_ttl, Duration::from_secs(60));
    assert_eq!(e.gc_max_bytes, 7);
    let kept = gc_settings(&e_file(), Some(""), Some(""));
    assert_eq!(kept.gc_ttl, Duration::from_secs(3600));
    // Invalid env keeps the file value.
    let bad = gc_settings(&e_file(), Some("abc"), Some("-3"));
    assert_eq!(bad.gc_ttl, Duration::from_secs(3600));
}

/// Swap settings: defaults, then `[swap]` keys, then env overrides win;
/// `llm_max_loaded` clamps to >= 1, `max_ttl_secs` to >= 1s, and invalid
/// env keeps the file value.
#[test]
fn swap_settings_precedence() {
    // Defaults: enabled, 10-minute idle TTL, single-resident capacity,
    // 24 h per-request TTL cap, nothing pinned.
    let d = swap_settings(&FileSwap::default(), None, None, None, None, None, None);
    assert!(d.enabled);
    assert_eq!(d.llm_ttl, Duration::from_secs(DEFAULT_SWAP_TTL_SECS));
    assert_eq!(d.llm_max_loaded, DEFAULT_SWAP_MAX_LOADED);
    assert_eq!(d.max_ttl, Duration::from_secs(DEFAULT_SWAP_MAX_TTL_SECS));
    assert_eq!(d.max_ttl, Duration::from_hours(24));
    assert_eq!(d.pin, Vec::<String>::new());
    // File keys.
    let f = swap_settings(
        &FileSwap {
            enabled: Some(false),
            llm_ttl_secs: Some(30),
            llm_max_loaded: Some(3),
            max_ttl_secs: Some(0),
            pin: Some(vec![
                " llm:a.gguf ".to_owned(),
                String::new(),
                "llm:b".to_owned(),
            ]),
            max_resident_bytes: Some(1 << 30),
            prefix_layout_diagnostics: Some(true),
        },
        None,
        None,
        None,
        None,
        None,
        None,
    );
    assert_eq!(f.max_resident_bytes, Some(1 << 30));
    assert!(f.prefix_layout_diagnostics);
    assert!(!f.enabled);
    assert_eq!(f.llm_ttl, Duration::from_secs(30));
    assert_eq!(f.llm_max_loaded, 3);
    assert_eq!(f.max_ttl, Duration::from_secs(1), "a 0 cap clamps to 1s");
    assert_eq!(f.pin, vec!["llm:a.gguf", "llm:b"]);
    // Env wins over file; empty env keeps the file value.
    let e = swap_settings(
        &f_file(),
        Some("5"),
        Some("4"),
        Some("120"),
        Some("llm:c,llm:d"),
        Some("2048"),
        Some("true"),
    );
    assert_eq!(e.max_resident_bytes, Some(2048));
    assert!(e.prefix_layout_diagnostics);
    assert!(e.enabled);
    assert_eq!(e.llm_ttl, Duration::from_secs(5));
    assert_eq!(e.llm_max_loaded, 4);
    assert_eq!(e.max_ttl, Duration::from_secs(120));
    assert_eq!(e.pin, vec!["llm:c", "llm:d"]);
    let kept = swap_settings(
        &f_file(),
        Some(""),
        Some(""),
        Some(""),
        Some(""),
        Some(""),
        Some(""),
    );
    assert_eq!(kept.llm_ttl, Duration::from_secs(30));
    assert_eq!(kept.llm_max_loaded, 3);
    assert_eq!(kept.max_ttl, Duration::from_secs(600));
    assert_eq!(kept.pin, vec!["llm:a"]);
    // Invalid env keeps the file value; a `0` capacity clamps to 1.
    let bad = swap_settings(
        &f_file(),
        Some("abc"),
        Some("0"),
        Some("abc"),
        None,
        Some("abc"),
        Some("bogus"),
    );
    assert_eq!(bad.max_resident_bytes, Some(1 << 30));
    assert!(
        bad.prefix_layout_diagnostics,
        "invalid env keeps the file value"
    );
    assert_eq!(bad.llm_ttl, Duration::from_secs(30));
    assert_eq!(bad.llm_max_loaded, 1);
    assert_eq!(bad.max_ttl, Duration::from_secs(600));
}

fn f_file() -> FileSwap {
    FileSwap {
        max_resident_bytes: Some(1 << 30),
        prefix_layout_diagnostics: Some(true),
        enabled: None,
        llm_ttl_secs: Some(30),
        llm_max_loaded: Some(3),
        max_ttl_secs: Some(600),
        pin: Some(vec!["llm:a".to_owned()]),
    }
}

fn e_file() -> FileJobs {
    FileJobs {
        gc_ttl: Some(3600),
        gc_max_bytes: None,
    }
}

/// Write a config TOML and load it (isolated temp file per call).
fn load_toml(tag: &str, text: &str) -> Result<LoadedConfig, String> {
    let base = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-entry-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).expect("test dir");
    let path = base.join("honkbox.toml");
    std::fs::write(&path, text).expect("write config");
    let loaded = load(Some(path), None);
    std::fs::remove_dir_all(&base).ok();
    loaded
}

/// `[[models.entry]]`: slug- and match-targeted entries parse with
/// cleaned aliases and verbatim capability overrides.
#[test]
fn models_entry_parses_both_targets() {
    let loaded = load_toml(
        "ok",
        "[models]\n\
         llm_dirs = [\"/tmp/llm\"]\n\
         [[models.entry]]\n\
         slug = \"llm:models--org--Repo/snapshots/sha/Model-Q8_0.gguf\"\n\
         aliases = [\"qwen3\", \" embed-model \"]\n\
         [models.entry.capabilities]\n\
         chat = false\n\
         embeddings = true\n\
         [[models.entry]]\n\
         match = \"Whisper-Bin.bin\"\n\
         aliases = [\"whisper\"]\n\
         [models.entry.capabilities]\n\
         tool_calling = true\n",
    )
    .expect("load config");
    let entries = &loaded.models.entries;
    assert_eq!(entries.len(), 2);
    assert_eq!(
        entries[0].slug.as_deref(),
        Some("llm:models--org--Repo/snapshots/sha/Model-Q8_0.gguf")
    );
    assert_eq!(entries[0].file_match, None);
    assert_eq!(entries[0].aliases, vec!["qwen3", "embed-model"]);
    assert_eq!(entries[0].capabilities.chat, Some(false));
    assert_eq!(entries[0].capabilities.embeddings, Some(true));
    assert_eq!(entries[0].capabilities.tool_calling, None);
    assert!(entries[0].capabilities.reclassifies_embedding());
    assert_eq!(entries[1].slug, None);
    assert_eq!(entries[1].file_match.as_deref(), Some("Whisper-Bin.bin"));
    assert_eq!(entries[1].aliases, vec!["whisper"]);
    assert_eq!(entries[1].capabilities.tool_calling, Some(true));
    // Cache JSON round-trips through the registry-cache column shape.
    let json = entries[0].capabilities.cache_json();
    assert_eq!(
        ModelCapabilitiesOverride::from_cache_json(&json),
        entries[0].capabilities
    );
}

/// `[[models.entry]] cache`: the per-slug KV cache knobs parse into the
/// slug-keyed map, an entry without a cache block contributes nothing,
/// and a zero context size (a zero-sized cache) is a config error.
#[test]
fn models_entry_cache_knobs_parse() {
    let loaded = load_toml(
        "cache",
        "[models]\n\
         [[models.entry]]\n\
         slug = \"llm:a.gguf\"\n\
         [models.entry.cache]\n\
         n_ctx = 4096\n\
         kv_quant = \"q8_0\"\n\
         n_gpu_layers = 0\n\
         offload = false\n",
    )
    .expect("load config");
    let knobs = loaded
        .models
        .cache
        .get("llm:a.gguf")
        .expect("cache knobs for the slug");
    assert_eq!(knobs.n_ctx, Some(4096));
    assert_eq!(knobs.kv_quant, Some(KvQuantConfig::Q8_0));
    assert_eq!(knobs.offload, Some(false));
    assert_eq!(knobs.n_gpu_layers, Some(0));

    let loaded = load_toml(
        "cache-absent",
        "[models]\n\
         [[models.entry]]\n\
         slug = \"llm:a.gguf\"\n",
    )
    .expect("load config");
    assert_eq!(loaded.models.cache.len(), 0);

    let err = load_toml(
        "cache-zero",
        "[models]\n\
         [[models.entry]]\n\
         slug = \"llm:a.gguf\"\n\
         [models.entry.cache]\n\
         n_ctx = 0\n",
    )
    .expect_err("zero n_ctx");
    assert!(err.contains("n_ctx"), "{err}");

    // A cache block on a match-targeted entry has no slug to key on.
    let err = load_toml(
        "cache-match",
        "[models]\n\
         [[models.entry]]\n\
         match = \"a.gguf\"\n\
         [models.entry.cache]\n\
         n_ctx = 4096\n",
    )
    .expect_err("cache without a slug");
    assert!(err.contains("slug"), "{err}");
}

/// `[llm] kv_cache_quant`: the global KV type default parses; an unknown
/// FILE spelling is a fatal config error (serde), per the
/// TASK-llm-kv-type-widening config contract.
#[test]
fn llm_kv_cache_quant_parses() {
    let loaded = load_toml("llm-quant", "[llm]\nkv_cache_quant = \"q4_0\"\n").expect("load config");
    assert_eq!(loaded.llm.kv_cache_quant, Some(KvQuantConfig::Q4_0));

    let loaded = load_toml("llm-quant-absent", "[models]\n").expect("load config");
    assert_eq!(loaded.llm.kv_cache_quant, None);

    let err = load_toml("llm-quant-bad", "[llm]\nkv_cache_quant = \"q6_k\"\n")
        .expect_err("unknown KV spelling");
    assert!(err.contains("kv_cache_quant"), "{err}");
}

/// Malformed `[[models.entry]]` declarations are config errors (the
/// whole load fails loudly — a half-applied binding is worse than a
/// failed boot).
#[test]
fn models_entry_declarations_are_validated() {
    let both = load_toml(
        "both",
        "[[models.entry]]\nslug = \"llm:a.gguf\"\nmatch = \"a.gguf\"\n",
    )
    .expect_err("both targets");
    assert!(both.contains("both slug and match"), "{both}");

    let neither =
        load_toml("neither", "[[models.entry]]\naliases = [\"x\"]\n").expect_err("no target");
    assert!(neither.contains("neither slug nor match"), "{neither}");

    let empty = load_toml("empty", "[[models.entry]]\nslug = \"   \"\n").expect_err("empty slug");
    assert!(empty.contains("slug is empty"), "{empty}");

    let dup = load_toml(
        "dup",
        "[[models.entry]]\nmatch = \"a.gguf\"\naliases = [\"x\", \" x \"]\n",
    )
    .expect_err("duplicate alias");
    assert!(dup.contains("twice"), "{dup}");
}

/// The explicit default marker plus the merged-config name rules: an
/// `advertise_as` outside the entry's own names, an empty name, one name
/// claimed by two entries, and a name colliding with another entry's
/// canonical slug are all config errors naming both sides.
#[test]
fn models_entry_advertise_as_and_name_collisions() {
    let loaded = load_toml(
        "adv-ok",
        "[[models.entry]]\n\
         slug = \"llm:a.gguf\"\n\
         aliases = [\"qwen4-35b\", \"qwen4-35b-q4_0\"]\n\
         advertise_as = \"qwen4-35b\"\n",
    )
    .expect("load config");
    assert_eq!(
        loaded.models.entries[0].advertise_as.as_deref(),
        Some("qwen4-35b")
    );

    // Absent marker: nothing is inferred here (the binding layer keeps the
    // first-alias behavior).
    let loaded =
        load_toml("adv-absent", "[[models.entry]]\nslug = \"llm:a.gguf\"\n").expect("load config");
    assert_eq!(loaded.models.entries[0].advertise_as, None);

    let unknown = load_toml(
        "adv-unknown",
        "[[models.entry]]\nslug = \"llm:a.gguf\"\naliases = [\"x\"]\nadvertise_as = \"y\"\n",
    )
    .expect_err("default outside the name set");
    assert!(
        unknown.contains("advertise_as") && unknown.contains("llm:a.gguf"),
        "{unknown}"
    );

    let empty = load_toml(
        "adv-empty",
        "[[models.entry]]\nslug = \"llm:a.gguf\"\naliases = [\"x\"]\nadvertise_as = \"  \"\n",
    )
    .expect_err("empty default");
    assert!(empty.contains("advertise_as is empty"), "{empty}");

    let blank = load_toml(
        "alias-empty",
        "[[models.entry]]\nslug = \"llm:a.gguf\"\naliases = [\"x\", \" \"]\n",
    )
    .expect_err("empty alias");
    assert!(blank.contains("empty alias"), "{blank}");

    let twice = load_toml(
        "name-twice",
        "[[models.entry]]\nslug = \"llm:a.gguf\"\naliases = [\"shared\"]\n\
         [[models.entry]]\nslug = \"llm:b.gguf\"\naliases = [\"shared\"]\n",
    )
    .expect_err("one name for two entries");
    assert!(
        twice.contains("shared") && twice.contains("llm:a.gguf") && twice.contains("llm:b.gguf"),
        "{twice}"
    );

    let vs_slug = load_toml(
        "name-vs-slug",
        "[[models.entry]]\nslug = \"llm:a.gguf\"\naliases = [\"llm:b.gguf\"]\n\
         [[models.entry]]\nslug = \"llm:b.gguf\"\n",
    )
    .expect_err("name colliding with another entry's slug");
    assert!(
        vs_slug.contains("canonical slug") && vs_slug.contains("llm:b.gguf"),
        "{vs_slug}"
    );
}
/// REQ-7: `[server] auth` + `[auth] api_key_env` parse from the file;
/// missing keys keep the defaults; invalid values are config errors.
#[test]
fn auth_settings_parse_and_validate() {
    // Defaults: no auth keys at all.
    let loaded = load_toml("auth-default", "[core]\n").expect("load");
    assert_eq!(loaded.auth.mode, AuthMode::None);
    assert_eq!(loaded.auth.api_key_env, "HONKBOX_API_KEY");

    // Both keys set (bearer + a custom env var NAME).
    let loaded = load_toml(
        "auth-bearer",
        concat!(
            "[server]\n",
            "auth = \"bearer\"\n",
            "\n",
            "[auth]\n",
            "api_key_env = \"MY_KEY_VAR\"\n"
        ),
    )
    .expect("load");
    assert_eq!(loaded.auth.mode, AuthMode::Bearer);
    assert_eq!(loaded.auth.api_key_env, "MY_KEY_VAR");

    // Explicit `none` is accepted (case/whitespace-insensitive).
    let loaded = load_toml("auth-none", "[server]\nauth = \" None \"\n").expect("load");
    assert_eq!(loaded.auth.mode, AuthMode::None);

    // An unknown mode is a config error naming the file.
    let err = load_toml("auth-bad", "[server]\nauth = \"magic\"\n").expect_err("bad auth mode");
    assert!(
        err.contains("honkbox.toml") && err.contains("magic"),
        "{err}"
    );

    // An empty env-var NAME is a config error.
    let err =
        load_toml("auth-empty-env", "[auth]\napi_key_env = \"   \"\n").expect_err("empty env name");
    assert!(err.contains("api_key_env"), "{err}");
}

/// REQ-7: the fail-closed bind check — `none` + non-loopback refuses,
/// the ack flag escapes, loopback and bearer pass.
#[test]
fn check_bind_auth_is_fail_closed() {
    // auth=none + loopback hosts: fine (127.x, ::1, localhost).
    for host in ["127.0.0.1", "localhost", "::1", "127.200.3.4"] {
        check_bind_auth(AuthMode::None, host, false).expect("loopback none");
    }
    // auth=none + non-loopback: refused unless acked.
    let err = check_bind_auth(AuthMode::None, "0.0.0.0", false).expect_err("no ack");
    assert!(err.contains("refusing to bind"), "{err}");
    check_bind_auth(AuthMode::None, "0.0.0.0", true).expect("acked");
    check_bind_auth(AuthMode::None, "192.168.1.10", false).expect_err("lan no ack");
    // bearer + non-loopback: allowed (the key is the protection).
    check_bind_auth(AuthMode::Bearer, "0.0.0.0", false).expect("bearer any bind");
}

/// REQ-6 Option A: `[server] queue_wait_secs` parses from the file with
/// env override; invalid env warns-and-keeps; `0` disables queueing.
#[test]
fn server_queue_wait_resolves() {
    // Default (no keys).
    let loaded = load_toml("queue-default", "[core]\n").expect("load");
    assert_eq!(
        loaded.server.queue_wait,
        Duration::from_secs(DEFAULT_QUEUE_WAIT_SECS)
    );

    // File key wins over the default.
    let loaded = load_toml("queue-file", "[server]\nqueue_wait_secs = 3\n").expect("load");
    assert_eq!(loaded.server.queue_wait, Duration::from_secs(3));

    // `0` is meaningful: queueing disabled.
    let loaded = load_toml("queue-zero", "[server]\nqueue_wait_secs = 0\n").expect("load");
    assert_eq!(loaded.server.queue_wait, Duration::ZERO);

    // Env wins over the file; invalid env keeps the file value.
    let loaded = server_settings(Some(3), Some("7"));
    assert_eq!(loaded.queue_wait, Duration::from_secs(7));
    let kept = server_settings(Some(3), Some("not-a-number"));
    assert_eq!(kept.queue_wait, Duration::from_secs(3));
    let empty = server_settings(Some(3), Some(""));
    assert_eq!(empty.queue_wait, Duration::from_secs(3));
}

/// A `u64::MAX` bound must clamp before it reaches an `Instant` in the
/// admission waiter (both the file and env stages).
#[test]
fn server_queue_wait_clamps_to_an_instant_safe_bound() {
    let from_file = server_settings(Some(u64::MAX), None);
    assert_eq!(from_file.queue_wait, MAX_QUEUE_WAIT);
    let from_env = server_settings(None, Some("18446744073709551615"));
    assert_eq!(from_env.queue_wait, MAX_QUEUE_WAIT);
    assert!(
        std::time::Instant::now()
            .checked_add(from_file.queue_wait)
            .is_some()
    );
}

/// `[ledger]` defaults keep the single-tenant dev flow: one GPU slot,
/// unmanaged budgets, depth-1 queues, and the queue TTL wired to the
/// `[server] queue_wait_secs` knob.
#[test]
fn ledger_defaults_keep_the_dev_flow() {
    let settings = ledger_settings(&FileLedger::default(), None, None, None, None, None, None)
        .expect("defaults");
    assert_eq!(settings.gpu_slots, 1);
    assert_eq!(settings.vram_budget_bytes, 0);
    assert_eq!(settings.ram_budget_bytes, 0);
    assert_eq!(settings.cpu_threads, 0);
    assert_eq!(settings.queue_cap, DEFAULT_LEDGER_QUEUE_CAP);
    assert_eq!(settings.queue_caps, Vec::<(ResourceKind, usize)>::new());
    assert_eq!(settings.vram_demand, Vec::<(ResourceKind, u64)>::new());

    let config = residency_config(&settings, Duration::from_secs(10));
    assert_eq!(config.capacities.gpu_slots, 1);
    assert_eq!(config.capacities.vram_bytes, 0);
    assert_eq!(config.kind(ResourceKind::Sd).queue_cap, 1);
    assert_eq!(config.kind(ResourceKind::Sd).ttl, Duration::from_secs(10));
    assert_eq!(config.kind(ResourceKind::Sd).demand.vram_bytes, 0);
    assert_eq!(config.kind(ResourceKind::Rag).demand.gpu_slots, 0);
}

/// `[ledger]` scalar knobs: env wins over the file, invalid env keeps
/// the previous stage, `queue_cap = 0` clamps to `1`.
#[test]
fn ledger_scalars_resolve_file_then_env() {
    let file = FileLedger {
        gpu_slots: Some(2),
        vram_budget_bytes: Some(100),
        queue_cap: Some(0),
        ..Default::default()
    };
    let settings = ledger_settings(&file, Some("4"), Some("200"), None, None, None, Some("5"))
        .expect("env overrides");
    assert_eq!(settings.gpu_slots, 4);
    assert_eq!(settings.vram_budget_bytes, 200);
    assert_eq!(settings.queue_cap, 5);
    // Untouched scalars keep the file value.
    assert_eq!(settings.ram_budget_bytes, 0);

    // Invalid env keeps the file stage.
    let kept = ledger_settings(&file, Some("bogus"), None, None, None, None, None).expect("kept");
    assert_eq!(kept.gpu_slots, 2);
    // A zero queue cap clamps to 1 (a zero queue would reject every
    // busy request before its TTL ever ran).
    assert_eq!(kept.queue_cap, 1);
    // Empty env counts as unset.
    let empty = ledger_settings(&file, Some(""), None, None, None, None, None).expect("empty");
    assert_eq!(empty.gpu_slots, 2);
    // A zero slot count clamps to one from either source, like queue_cap.
    let zero_file = ledger_settings(
        &FileLedger {
            gpu_slots: Some(0),
            ..Default::default()
        },
        None,
        None,
        None,
        None,
        None,
        None,
    )
    .expect("zero file");
    assert_eq!(zero_file.gpu_slots, 1);
    let zero_env =
        ledger_settings(&file, Some("0"), None, None, None, None, None).expect("zero env");
    assert_eq!(zero_env.gpu_slots, 1);
}

/// `[ledger.queue_caps]` / `[ledger.vram_demand]` override per kind;
/// unknown kind labels are config errors (a silently ignored typo
/// would admit far more than the operator wrote).
#[test]
fn ledger_kind_maps_validate_and_override() {
    let file = FileLedger {
        queue_caps: Some(BTreeMap::from([("sd".to_owned(), 2), ("3d".to_owned(), 4)])),
        vram_demand: Some(BTreeMap::from([("llm".to_owned(), 4_000_000_000)])),
        ..Default::default()
    };
    let settings = ledger_settings(&file, None, None, None, None, None, None).expect("maps");
    assert!(settings.queue_caps.contains(&(ResourceKind::Sd, 2)));
    assert!(settings.queue_caps.contains(&(ResourceKind::ThreeD, 4)));
    let config = residency_config(&settings, Duration::from_secs(1));
    assert_eq!(config.kind(ResourceKind::Sd).queue_cap, 2);
    assert_eq!(config.kind(ResourceKind::ThreeD).queue_cap, 4);
    assert_eq!(config.kind(ResourceKind::Ocr).queue_cap, 1);
    assert_eq!(
        config.kind(ResourceKind::Llm).demand.vram_bytes,
        4_000_000_000
    );

    let bad = FileLedger {
        queue_caps: Some(BTreeMap::from([("audio".to_owned(), 2)])),
        ..Default::default()
    };
    let err = ledger_settings(&bad, None, None, None, None, None, None).unwrap_err();
    assert!(err.contains("unknown kind"), "{err}");
    assert!(err.contains("audio"), "{err}");
}

/// The `[ledger]` file table parses end-to-end through `load` (and a
/// missing table keeps the defaults).
#[test]
fn ledger_file_table_parses() {
    let loaded = load_toml("ledger-absent", "[core]\n").expect("load");
    assert_eq!(loaded.ledger, LedgerSettings::default());

    let loaded = load_toml(
        "ledger-file",
        "[ledger]\n\
         gpu_slots = 2\n\
         vram_budget_bytes = 8_000_000_000\n\
         queue_cap = 3\n\
         [ledger.queue_caps]\n\
         sd = 2\n",
    )
    .expect("load");
    assert_eq!(loaded.ledger.gpu_slots, 2);
    assert_eq!(loaded.ledger.vram_budget_bytes, 8_000_000_000);
    assert_eq!(loaded.ledger.queue_cap, 3);
    assert_eq!(loaded.ledger.queue_caps, vec![(ResourceKind::Sd, 2)]);
}

/// `--host` parsing: `localhost` maps to the IPv4 loopback; real IPs
/// (v4 and v6) pass through; garbage is an error.
#[test]
fn parse_bind_host_accepts_ips_and_localhost() {
    assert_eq!(
        parse_bind_host("localhost").expect("localhost"),
        std::net::IpAddr::from([127, 0, 0, 1])
    );
    assert_eq!(
        parse_bind_host("::1").expect("v6 loopback"),
        std::net::IpAddr::from([0, 0, 0, 0, 0, 0, 0, 1])
    );
    assert!(parse_bind_host("not-an-ip").is_err());
}

#[test]
fn nsfw_file_stage_defaults_and_validation() {
    let where_ = "test.toml";
    let default = resolve_nsfw(&FileNsfw::default(), where_).expect("defaults");
    assert_eq!(default, NsfwConfig::default());
    assert_eq!(default.classifier_bin, None);

    let good = FileNsfw {
        enabled: Some(true),
        policy: Some(" block ".to_owned()),
        model_version: Some(" v2 ".to_owned()),
        threshold: Some(0.25),
        classifier_bin: Some(" ~/models/nsfw.bin ".to_owned()),
    };
    let got = resolve_nsfw(&good, where_).expect("valid nsfw");
    assert!(got.enabled);
    assert_eq!(got.policy, "block");
    assert_eq!(got.model_version, "v2");
    assert!((got.threshold - 0.25).abs() < 1e-9);
    assert_eq!(got.classifier_bin, Some(expand_home("~/models/nsfw.bin")));

    let bad_policy = FileNsfw {
        policy: Some("quarantine".to_owned()),
        ..FileNsfw::default()
    };
    assert!(
        resolve_nsfw(&bad_policy, where_)
            .unwrap_err()
            .contains("[safety.nsfw] policy")
    );
    let bad_path = FileNsfw {
        classifier_bin: Some("  ".to_owned()),
        ..FileNsfw::default()
    };
    assert!(
        resolve_nsfw(&bad_path, where_)
            .unwrap_err()
            .contains("[safety.nsfw] classifier_bin")
    );
    for threshold in [-0.1, 1.1, f64::NAN] {
        let bad = FileNsfw {
            threshold: Some(threshold),
            ..FileNsfw::default()
        };
        assert!(
            resolve_nsfw(&bad, where_)
                .unwrap_err()
                .contains("[safety.nsfw] threshold")
        );
    }
}

#[test]
fn scope_names_are_validated_and_deduped() {
    let where_ = "test.toml";
    let raw = vec![
        FileScope {
            api_key_env: " KEY_A ".to_owned(),
            scopes: vec![" read ".to_owned(), String::new(), "write".to_owned()],
        },
        FileScope {
            api_key_env: "KEY_A".to_owned(),
            scopes: vec!["admin".to_owned()],
        },
        FileScope {
            api_key_env: "KEY_B".to_owned(),
            scopes: vec![],
        },
    ];
    let got = parse_scopes(&raw, where_).expect("valid scopes");
    assert_eq!(got.len(), 2);
    assert_eq!(got[0].api_key_env, "KEY_A");
    assert_eq!(got[0].scopes, vec!["read", "write"]);
    assert_eq!(got[1].api_key_env, "KEY_B");

    let bad = vec![FileScope {
        api_key_env: "  ".to_owned(),
        scopes: vec![],
    }];
    assert!(parse_scopes(&bad, where_).unwrap_err().contains("#0"));
}

#[test]
fn python_venv_default_follows_data_dir() {
    assert_eq!(python_venv_default(None), PathBuf::from("sidecar/venv"));
    assert_eq!(
        python_venv_default(Some(Path::new("/tmp/hb"))),
        PathBuf::from("/tmp/hb/sidecar/venv")
    );
}

#[test]
fn env_names_are_trimmed_and_empty_rejected() {
    assert_eq!(
        parse_env_name("  HONKBOX_X  ", "[auth] signed_url_secret_env", "t.toml").expect("name"),
        "HONKBOX_X"
    );
    assert!(parse_env_name("  ", "[auth] signed_url_secret_env", "t.toml").is_err());
}

/// Unknown/typoed keys warn (path + key only) and never fail the load or
/// apply: `queeu_wait_secs` stays inert, the typoed section is ignored, and
/// the value under an unknown key never reaches the warning text.
#[test]
fn unknown_config_keys_warn_but_load_succeeds() {
    let base = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-unknown-keys-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).expect("test dir");
    let path = base.join("honkbox.toml");
    std::fs::write(
        &path,
        "[server]\nqueeu_wait_secs = 3\napi_key = \"do-not-log-me\"\n\n[modelz]\nllm_dirs = [\"/tmp/typo-root\"]\n",
    )
    .expect("write config");
    let loaded = load(Some(path.clone()), Some(base.clone())).expect("unknown keys still load");
    let text = loaded.warnings.join("\n");
    let display = path.display().to_string();
    std::fs::remove_dir_all(&base).ok();

    assert!(
        text.contains(&format!(
            "config {display}: unknown key [server] queeu_wait_secs"
        )),
        "nested warning names path + key: {text}"
    );
    assert!(
        text.contains("[server] api_key"),
        "unused key warned: {text}"
    );
    assert!(
        text.contains("unknown top-level section/key [modelz]"),
        "unknown section warned: {text}"
    );
    assert!(
        !text.contains("do-not-log-me"),
        "warning must not echo values: {text}"
    );
    // The typo never takes effect; the default stays unless env overrides it.
    if std::env::var("HONKBOX_QUEUE_WAIT_SECS").is_err() {
        assert_eq!(loaded.server.queue_wait.as_secs(), DEFAULT_QUEUE_WAIT_SECS);
    }
}

/// Known keys (the shapes `honkbox.example.toml` documents) stay silent and
/// keep their effective settings.
#[test]
fn known_config_keys_warn_never() {
    let base = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-known-keys-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).expect("test dir");
    let path = base.join("honkbox.toml");
    std::fs::write(
        &path,
        "[server]\nqueue_wait_secs = 7\n\n[models]\nvram_budget_bytes = 123456\n",
    )
    .expect("write config");
    let loaded = load(Some(path), Some(base.clone())).expect("known keys load");
    std::fs::remove_dir_all(&base).ok();

    assert!(loaded.warnings.is_empty(), "{:?}", loaded.warnings);
    if std::env::var("HONKBOX_QUEUE_WAIT_SECS").is_err() {
        assert_eq!(loaded.server.queue_wait.as_secs(), 7);
    }
    if std::env::var("HONKBOX_VRAM_BUDGET").is_err() {
        assert_eq!(loaded.models.vram_budget_bytes, Some(123_456));
    }
}

/// The shipped example is a valid config: every documented key is known.
#[test]
fn example_config_has_no_unknown_keys() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../honkbox.example.toml");
    let mut staged = RootStages::defaults();
    let mut stt_from_file = false;
    let mut tts_from_file = false;
    let staged_result = stage_config_file(
        Some(&path),
        &mut staged,
        &mut stt_from_file,
        &mut tts_from_file,
    )
    .expect("example config stages");
    assert!(
        staged_result.unknown_keys.is_empty(),
        "{:?}",
        staged_result.unknown_keys
    );
}

#[test]
fn downloads_token_env_names_resolve_file_then_env() {
    let file = super::file::FileDownloads {
        hf_token_env: Some("HF_TOKEN".to_owned()),
        civitai_token_env: Some("CIVITAI_TOKEN".to_owned()),
        github_token_env: Some("GITHUB_TOKEN".to_owned()),
        modelscope_token_env: Some("MODELSCOPE_TOKEN".to_owned()),
        zenodo_token_env: Some("ZENODO_TOKEN".to_owned()),
    };
    let cfg =
        super::downloads::downloads_settings(&file, None, None, None, None, None).expect("resolve");
    assert_eq!(cfg.hf_token_env.as_deref(), Some("HF_TOKEN"));
    assert_eq!(cfg.civitai_token_env.as_deref(), Some("CIVITAI_TOKEN"));
    assert_eq!(cfg.github_token_env.as_deref(), Some("GITHUB_TOKEN"));
    assert_eq!(
        cfg.modelscope_token_env.as_deref(),
        Some("MODELSCOPE_TOKEN")
    );
    assert_eq!(cfg.zenodo_token_env.as_deref(), Some("ZENODO_TOKEN"));

    let cfg = super::downloads::downloads_settings(
        &file,
        Some("MY_HF"),
        Some("MY_CIVITAI"),
        Some("MY_GITHUB"),
        Some("MY_MODELSCOPE"),
        Some("MY_ZENODO"),
    )
    .expect("env override");
    assert_eq!(cfg.hf_token_env.as_deref(), Some("MY_HF"));
    assert_eq!(cfg.civitai_token_env.as_deref(), Some("MY_CIVITAI"));
    assert_eq!(cfg.github_token_env.as_deref(), Some("MY_GITHUB"));
    assert_eq!(cfg.modelscope_token_env.as_deref(), Some("MY_MODELSCOPE"));
    assert_eq!(cfg.zenodo_token_env.as_deref(), Some("MY_ZENODO"));

    let bad = super::downloads::downloads_settings(
        &super::file::FileDownloads {
            hf_token_env: Some("bad-name".to_owned()),
            civitai_token_env: None,
            github_token_env: None,
            modelscope_token_env: None,
            zenodo_token_env: None,
        },
        None,
        None,
        None,
        None,
        None,
    );
    assert!(bad.is_err());
}

#[test]
fn env_file_resolve_and_init() {
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-env-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let path = super::env_file::resolve_env_file(None, None, Some(dir.as_path()));
    assert_eq!(path, Some(dir.join("honkbox.env")));

    let explicit = dir.join("custom.env");
    let path = super::env_file::resolve_env_file(Some(explicit.clone()), None, Some(dir.as_path()));
    assert_eq!(path, Some(explicit));

    let env_path = dir.join("from-env.env");
    let path = super::env_file::resolve_env_file(
        None,
        Some(std::ffi::OsString::from(env_path.as_os_str())),
        Some(dir.as_path()),
    );
    assert_eq!(path, Some(env_path));

    let target = dir.join("honkbox.env");
    assert!(!target.exists());
    assert!(super::env_file::init_env_file(&target).expect("init"));
    assert!(target.exists());
    let content = std::fs::read_to_string(&target).expect("read");
    assert!(content.contains("HF_TOKEN="));
    assert!(content.contains("CIVITAI_TOKEN="));
    // never overwrites
    assert!(!super::env_file::init_env_file(&target).expect("second init"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn env_file_loads_into_store() {
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-env-load-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let path = dir.join("honkbox.env");
    // unique keys to avoid cross-test collisions
    let k_new = "HONKBOX_TEST_ENVFILE_NEW_9X3";
    let k_quoted = "HONKBOX_TEST_ENVFILE_QUOTED_9X3";
    std::fs::write(
        &path,
        format!("# comment\n\nexport {k_new}=from_file\n{k_quoted}=\"hello\"\n"),
    )
    .expect("write");
    let n = super::env_file::load_env_file(&path).expect("load");
    assert!(n >= 2);
    assert_eq!(super::env_file::get(k_new).as_deref(), Some("from_file"));
    assert_eq!(super::env_file::get(k_quoted).as_deref(), Some("hello"));
    // missing file is not an error
    let n = super::env_file::load_env_file(&dir.join("missing.env")).expect("missing");
    assert_eq!(n, 0);
    // malformed line errors
    let bad = dir.join("bad.env");
    std::fs::write(&bad, "BAD LINE NO EQUALS\n").expect("write");
    let err = super::env_file::load_env_file(&bad).unwrap_err();
    assert!(err.contains("expected KEY=VALUE"));
    let _ = std::fs::remove_dir_all(&dir);
}
