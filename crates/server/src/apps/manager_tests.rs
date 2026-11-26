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
