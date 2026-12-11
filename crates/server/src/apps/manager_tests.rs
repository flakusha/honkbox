use super::*;

#[test]
fn all_apps_start_off_and_are_listed() {
    let manager =
        Manager::new(ManagedAppsConfig::default(), None, "http://127.0.0.1:8188").unwrap();
    let list = manager.list();
    assert_eq!(list.len(), 2);
    assert!(list.iter().all(|app| app.state == AppState::Stopped));
    assert!(!manager.ready("comfyui"));
}

#[test]
fn non_loopback_upstream_is_rejected() {
    assert!(Manager::new(ManagedAppsConfig::default(), None, "http://0.0.0.0:8188").is_err());
    assert!(
        Manager::new(
            ManagedAppsConfig::default(),
            None,
            "http://user:pw@127.0.0.1:8188"
        )
        .is_err()
    );
}

#[test]
fn disabled_app_start_is_named_501() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let manager = Arc::new(
        Manager::new(ManagedAppsConfig::default(), None, "http://127.0.0.1:8188").unwrap(),
    );
    let err = rt.block_on(manager.start("comfyui")).unwrap_err();
    assert_eq!(err.status, StatusCode::NOT_IMPLEMENTED);
    assert!(err.message.contains("not enabled"));
}

#[test]
fn health_timeout_floor_is_applied() {
    let file = crate::config::FileApps {
        comfyui: Some(crate::config::FileApp {
            enabled: Some(true),
            launch: Some("installation".into()),
            health_timeout_secs: Some(1),
            ..Default::default()
        }),
        ..Default::default()
    };
    let apps = crate::config::managed_apps_config(file).unwrap();
    assert_eq!(apps.comfyui.launch, ManagedAppLaunch::Installation);
    assert_eq!(apps.comfyui.health_timeout_secs, MIN_HEALTH_SECS);
    assert!(!apps.llama_server.enabled);
}

#[test]
fn managed_llama_keys_parse_and_default_off() {
    let file = crate::config::FileApps {
        llama_server: Some(crate::config::FileApp {
            enabled: Some(true),
            auto_start: Some(true),
            n_gpu_layers: Some(99),
            n_ctx: Some(8192),
            threads: Some(8),
            mmproj: Some("/tmp/mmproj.gguf".into()),
            embedding: Some(true),
            ..Default::default()
        }),
        ..Default::default()
    };
    let apps = crate::config::managed_apps_config(file).unwrap();
    let cfg = &apps.llama_server;
    assert!(cfg.enabled && cfg.auto_start && cfg.embedding);
    assert_eq!(cfg.n_gpu_layers, Some(99));
    assert_eq!(cfg.n_ctx, Some(8192));
    assert_eq!(cfg.threads, Some(8));
    assert_eq!(
        cfg.mmproj.as_deref(),
        Some(std::path::Path::new("/tmp/mmproj.gguf"))
    );
    let off = ManagedAppsConfig::default().llama_server;
    assert!(
        !off.auto_start && !off.embedding && off.n_gpu_layers.is_none() && off.mmproj.is_none()
    );
}

#[test]
fn llama_extra_args_only_when_configured() {
    let mut cfg = ManagedAppConfig::new(ManagedAppResource::Llm);
    let mut args: Vec<String> = Vec::new();
    llama_extra_args(&mut args, &cfg, None);
    assert_eq!(args.len(), 0);
    cfg.n_gpu_layers = Some(0);
    cfg.n_ctx = Some(4096);
    cfg.threads = Some(4);
    cfg.embedding = true;
    llama_extra_args(
        &mut args,
        &cfg,
        Some(std::path::Path::new("/m/mmproj.gguf")),
    );
    assert_eq!(
        args,
        [
            "--n-gpu-layers",
            "0",
            "--ctx-size",
            "4096",
            "--threads",
            "4",
            "--mmproj",
            "/m/mmproj.gguf",
            "--embedding"
        ]
    );
}

#[test]
fn api_key_debug_is_redacted() {
    let rendered = format!("{:?}", ApiKey("secret-value".into()));
    assert!(!rendered.contains("secret-value"), "{rendered}");
    assert!(rendered.contains("REDACTED"));
}
