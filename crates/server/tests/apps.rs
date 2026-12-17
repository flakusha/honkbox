#![cfg(unix)]

//! Managed app lifecycle contract: config-only launch modes, version probe,
//! allowlisted argv, readiness transitions, process-group teardown with no
//! orphan, and bearer-gated `/comfyui` honesty.

#[allow(dead_code)]
#[path = "../src/admission.rs"]
mod admission;
#[allow(dead_code)]
#[path = "../src/artifacts.rs"]
mod artifacts;
#[allow(dead_code)]
#[path = "../src/catalog.rs"]
mod catalog;
#[allow(dead_code)]
#[path = "../src/config.rs"]
mod config;
#[allow(dead_code)]
#[path = "../src/container.rs"]
mod container;
#[allow(dead_code)]
#[path = "../src/downloads.rs"]
mod downloads;
#[allow(dead_code)]
#[path = "../src/formats.rs"]
mod formats;
#[path = "../src/job_journal.rs"]
mod job_journal;
#[allow(dead_code)]
#[path = "../src/jobs.rs"]
mod jobs;
#[allow(dead_code)]
#[path = "../src/jobs_registry.rs"]
mod jobs_registry;
#[allow(dead_code)]
#[path = "../src/metrics.rs"]
mod metrics;
#[allow(dead_code)]
#[path = "../src/ora.rs"]
mod ora;
#[allow(dead_code)]
#[path = "../src/raster.rs"]
mod raster;
#[path = "../src/routes.rs"]
mod routes;
#[allow(dead_code)]
#[path = "../src/svg.rs"]
mod svg;
#[allow(dead_code)]
#[path = "../src/swap.rs"]
mod swap;
#[allow(dead_code)]
#[path = "../src/texture_postprocess.rs"]
mod texture_postprocess;

#[allow(dead_code)]
#[path = "../src/salvo_app.rs"]
mod salvo_app;
#[allow(dead_code)]
#[path = "../src/salvo_middleware.rs"]
mod salvo_middleware;
#[path = "../src/salvo_routes/mod.rs"]
mod salvo_routes;
#[allow(dead_code)]
#[path = "../src/salvo_support.rs"]
mod salvo_support;
#[allow(dead_code)]
#[path = "../src/salvo_version.rs"]
mod salvo_version;

#[path = "support/listener.rs"]
mod listener;

use std::io::{Read as _, Write as _};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use listener::TestServer;
use reqwest::StatusCode;

use config::{ManagedAppLaunch, ManagedAppsConfig};
use honkbox_external_tools::{
    Config as ToolsConfig, Registry as ToolsRegistry, Status as ToolStatus, ToolId,
};
use routes::{AppConfig, AuthConfig, AuthMode, ManagedAppManager, set_env_var};
use routes::{set_manager_for_tests, set_registry_for_tests};

static SEQ: AtomicUsize = AtomicUsize::new(0);
/// The residency ledger has one slot per kind; lease-holding tests serialize.
static LEASE_LOCK: std::sync::LazyLock<tokio::sync::Mutex<()>> =
    std::sync::LazyLock::new(|| tokio::sync::Mutex::new(()));
/// The manager and external-tools slots are global; tests that swap them serialize.
static SLOT_LOCK: std::sync::LazyLock<tokio::sync::Mutex<()>> =
    std::sync::LazyLock::new(|| tokio::sync::Mutex::new(()));

/// Unique temp dir per test; nothing under a fixed port or shared data dir.
fn scratch(tag: &str) -> PathBuf {
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-apps-{tag}-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A fake PATH binary: `--version` probe, argv log, optional helper child.
fn fake_binary(path: &Path, argv_log: &Path, helper_pid: Option<&Path>) {
    let helper = helper_pid.map_or_else(String::new, |p| {
        format!("sleep 300 & echo $! > '{}'\n", p.display())
    });
    std::fs::write(
        path,
        format!(
            "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo 'llama-server 9.9.9'; exit 0; fi\nif [ \"$1\" = \"--help\" ]; then echo 'usage: --cache-disk'; exit 0; fi\nprintf '%s\\n' \"$@\" > '{}'\necho fixture-stderr >&2\n{helper}while :; do sleep 1; done\n",
            argv_log.display()
        ),
    )
    .unwrap();
    set_mode(path);
}

fn set_mode(path: &Path) {
    use std::os::unix::fs::PermissionsExt as _;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
}

/// Counted loopback responder serving ONE route; other paths are 404. The
/// first `loading` requests to that route are 503, later ones 200. No real app
/// or GPU is involved.
fn health_server(port: u16, loading: usize, ready_path: &str) {
    let listener = TcpListener::bind(("127.0.0.1", port)).unwrap();
    let prefix = format!("GET {ready_path} ");
    std::thread::spawn(move || {
        let seen = AtomicUsize::new(0);
        for stream in listener.incoming().flatten() {
            let mut stream = stream;
            let mut buf = [0_u8; 256];
            let read = stream.read(&mut buf).unwrap_or(0);
            let served = String::from_utf8_lossy(&buf[..read]).starts_with(&prefix);
            let count = seen.fetch_add(1, Ordering::Relaxed);
            let (status, body) = if !served {
                ("404 Not Found", "404")
            } else if count < loading {
                ("503 Service Unavailable", "503")
            } else {
                ("200 OK", "200")
            };
            let reply = format!(
                "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(reply.as_bytes());
        }
    });
}

fn free_port() -> u16 {
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    listener.local_addr().unwrap().port()
}

fn llama_config(binary: &Path, port: u16) -> ManagedAppsConfig {
    let mut cfg = ManagedAppsConfig::default();
    cfg.llama_server.enabled = true;
    cfg.llama_server.binary = Some(binary.to_path_buf());
    cfg.llama_server.model = Some(PathBuf::from("/models/fixture.gguf"));
    cfg.llama_server.port = Some(port);
    cfg.llama_server.health_timeout_secs = 15;
    cfg
}

fn comfy_config(
    launch: ManagedAppLaunch,
    root: &Path,
    script: Option<&Path>,
    port: u16,
) -> ManagedAppsConfig {
    let mut cfg = ManagedAppsConfig::default();
    cfg.comfyui.enabled = true;
    cfg.comfyui.launch = launch;
    cfg.comfyui.installation = Some(root.to_path_buf());
    cfg.comfyui.script = script.map(Path::to_path_buf);
    cfg.comfyui.port = Some(port);
    cfg.comfyui.health_timeout_secs = 15;
    cfg
}

async fn wait_for(manager: &ManagedAppManager, id: &str, state: routes::AppState) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline {
        if manager
            .status(id)
            .is_some_and(|status| status.state == state)
        {
            return;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("app {id} never reached {}", state.as_str());
}

fn alive(pid: u32) -> bool {
    std::fs::metadata(format!("/proc/{pid}")).is_ok()
}

fn gone_within(pid: u32) -> bool {
    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline {
        if !alive(pid) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    !alive(pid)
}

#[tokio::test]
async fn llama_version_probe_argv_and_group_teardown() {
    let _lease_serial = LEASE_LOCK.lock().await;
    let dir = scratch("llama");
    let binary = dir.join("fake-llama-server");
    let argv = dir.join("argv");
    let helper_pid = dir.join("helper.pid");
    fake_binary(&binary, &argv, Some(&helper_pid));
    let port = free_port();
    health_server(port, 0, "/health");
    let manager = Arc::new(
        ManagedAppManager::new(
            llama_config(&binary, port),
            Some(dir.clone()),
            "http://127.0.0.1:8188",
        )
        .unwrap(),
    );
    manager.start("llama_server").await.unwrap();
    wait_for(&manager, "llama_server", routes::AppState::Ready).await;
    let status = manager.status("llama_server").unwrap();
    assert_eq!(status.version.as_deref(), Some("9.9.9"));
    assert!(status.endpoint.is_some());
    let captured = std::fs::read_to_string(&argv).unwrap();
    for flag in [
        "--model",
        "--host",
        "--port",
        "--api-key",
        "--cors-origins",
        "localhost",
        "--no-webui",
    ] {
        assert!(captured.contains(flag), "missing {flag} in {captured}");
    }
    assert!(
        !captured.contains("--tools")
            && !captured.contains("--agent")
            && !captured.contains("--mcp")
    );
    let helper = std::fs::read_to_string(&helper_pid)
        .unwrap()
        .trim()
        .parse::<u32>()
        .unwrap();
    assert!(alive(helper));
    manager.stop("llama_server").await.unwrap();
    assert_eq!(
        manager.status("llama_server").unwrap().state,
        routes::AppState::Stopped
    );
    assert!(!manager.ready("llama_server"));
    assert!(gone_within(helper), "helper survived group teardown");
    manager.shutdown().await;
}

#[tokio::test]
async fn crashed_app_is_failed_with_stderr_tail_and_no_endpoint() {
    let _lease_serial = LEASE_LOCK.lock().await;
    let dir = scratch("crash");
    let binary = dir.join("fake-llama-server");
    let argv = dir.join("argv");
    std::fs::write(
        &binary,
        "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo 'llama-server 9.9.9'; exit 0; fi\necho crash-marker >&2\nexit 1\n",
    )
    .unwrap();
    set_mode(&binary);
    let port = free_port();
    let manager = Arc::new(
        ManagedAppManager::new(
            llama_config(&binary, port),
            Some(dir),
            "http://127.0.0.1:8188",
        )
        .unwrap(),
    );
    manager.start("llama_server").await.unwrap();
    wait_for(&manager, "llama_server", routes::AppState::Failed).await;
    let status = manager.status("llama_server").unwrap();
    assert!(
        status
            .error
            .is_some_and(|error| error.contains("crash-marker"))
    );
    assert!(status.endpoint.is_none());
    assert!(!manager.ready("llama_server"));
    let _ = argv;
    manager.shutdown().await;
}

#[tokio::test]
async fn start_await_ready_reports_ready_then_failure() {
    let _lease_serial = LEASE_LOCK.lock().await;
    // Ready: a fake binary plus a loopback /health responder.
    let dir = scratch("await-ready");
    let binary = dir.join("fake-llama-server");
    let argv = dir.join("argv");
    fake_binary(&binary, &argv, None);
    let port = free_port();
    health_server(port, 0, "/health");
    let manager = Arc::new(
        ManagedAppManager::new(
            llama_config(&binary, port),
            Some(dir.clone()),
            "http://127.0.0.1:8188",
        )
        .unwrap(),
    );
    manager
        .start_await_ready("llama_server", Duration::from_secs(10))
        .await
        .expect("ready");
    assert!(manager.ready("llama_server"));
    manager.shutdown().await;

    // Failure: the child crashes, so the helper returns the named error.
    let dir = scratch("await-fail");
    let binary = dir.join("fake-llama-server");
    std::fs::write(
        &binary,
        "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo 'llama-server 9.9.9'; exit 0; fi\necho crash-marker >&2\nexit 1\n",
    )
    .unwrap();
    set_mode(&binary);
    let port = free_port();
    let manager = Arc::new(
        ManagedAppManager::new(
            llama_config(&binary, port),
            Some(dir),
            "http://127.0.0.1:8188",
        )
        .unwrap(),
    );
    let err = manager
        .start_await_ready("llama_server", Duration::from_secs(10))
        .await
        .expect_err("crashed child");
    assert!(err.contains("crash-marker"), "{err}");
    manager.shutdown().await;
}

#[tokio::test]
async fn comfyui_installation_and_script_modes_use_allowlisted_argv() {
    let _lease_serial = LEASE_LOCK.lock().await;
    for (tag, launch, script_name) in [
        ("install", ManagedAppLaunch::Installation, None),
        ("script", ManagedAppLaunch::Script, Some("start_local.py")),
    ] {
        let dir = scratch(tag);
        let root = dir.join("comfyui");
        let venv = root.join(".venv/bin");
        std::fs::create_dir_all(&venv).unwrap();
        std::fs::write(root.join("main.py"), "# fixture\n").unwrap();
        std::fs::write(
            root.join("comfyui_version.py"),
            "__version__ = \"0.46.0\"\n",
        )
        .unwrap();
        let python = venv.join("python");
        let argv = dir.join("argv");
        std::fs::write(
            &python,
            format!(
                "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo 'Python 3.12.0'; exit 0; fi\nprintf '%s\\n' \"$@\" > '{}'\nwhile :; do sleep 1; done\n",
                argv.display()
            ),
        )
        .unwrap();
        set_mode(&python);
        let script = script_name.map(|name| {
            let path = root.join("scripts").join(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, "# fixture launcher\n").unwrap();
            path
        });
        let port = free_port();
        // ComfyUI registers /queue, not /health: a probe of /health gets 404.
        health_server(port, 1, "/queue"); // one 503 then 200: countdown restarts
        let manager = Arc::new(
            ManagedAppManager::new(
                comfy_config(launch, &root, script.as_deref(), port),
                Some(dir),
                "http://127.0.0.1:8188",
            )
            .unwrap(),
        );
        manager.start("comfyui").await.unwrap();
        wait_for(&manager, "comfyui", routes::AppState::Ready).await;
        let status = manager.status("comfyui").unwrap();
        assert_eq!(status.version.as_deref(), Some("0.46.0"));
        let captured = std::fs::read_to_string(&argv).unwrap();
        assert!(captured.contains("--listen"), "{captured}");
        assert!(captured.contains("--port"), "{captured}");
        assert!(captured.contains("--disable-auto-launch"), "{captured}");
        if launch == ManagedAppLaunch::Installation {
            assert!(captured.contains("main.py"), "{captured}");
        } else {
            assert!(captured.contains("start_local.py"), "{captured}");
        }
        assert!(!captured.contains("--tools") && !captured.contains("--agent"));
        manager.stop("comfyui").await.unwrap();
        assert!(!manager.ready("comfyui"));
        manager.shutdown().await;
    }
}

fn test_app_config() -> AppConfig {
    AppConfig {
        recognition: Arc::new(honkbox_recognition_worker::StubRecognition),
        auth: AuthConfig {
            mode: AuthMode::Bearer,
            api_key_env: "HONKBOX_TEST_APPS_KEY".to_owned(),
            jwt: crate::config::JwtConfig::default(),
        },
        dev: false,
        web_dist_dir: "web-dist".into(),
        catalog: Arc::new(RwLock::new(Arc::new(honkbox_api_types::ModelCatalog {
            object: "list".to_owned(),
            data: Vec::new(),
        }))),
        roots: honkbox_registry::ModelRoots {
            llm_dirs: Vec::new(),
            comfyui_dirs: Vec::new(),
            stt_dirs: Vec::new(),
            tts_dirs: Vec::new(),
            ocr_dirs: Vec::new(),
        },
        llm_model: None,
        stt_model: None,
        tts_model: None,
        llm: Arc::new(honkbox_llm_worker::StubLlm::default()),
        stt: Arc::new(honkbox_audio_worker::StubStt),
        tts: Arc::new(honkbox_audio_worker::StubTts),
        sd: Arc::new(honkbox_sd_core::StubPipeline),
        sd_model: None,
        swap: None,
        embed: Arc::new(swap::stub_embed_cache()),
        swap_max_ttl: Duration::from_hours(24),
        data_dir: None,
        artifacts: Arc::new(artifacts::Registry::new(
            None,
            config::DEFAULT_ARTIFACT_MAX_BYTES,
        )),
        vram_budget: None,
        model_entries: Vec::new(),
        downloads: Arc::new(downloads::DownloadManager::new(None).unwrap()),
    }
}

#[tokio::test]
async fn admin_routes_are_bearer_gated_and_comfyui_stays_honest_when_down() {
    const KEY_ENV: &str = "HONKBOX_TEST_APPS_KEY";
    let _slot_serial = SLOT_LOCK.lock().await;
    set_env_var(KEY_ENV, Some("test-apps-key"));
    let manager = Arc::new(
        ManagedAppManager::new(ManagedAppsConfig::default(), None, "http://127.0.0.1:8188")
            .unwrap(),
    );
    set_manager_for_tests(Some(Arc::clone(&manager)));
    let server = TestServer::start(salvo_app::router(&Arc::new(test_app_config()))).await;
    let get_apps = server.get("/v1/apps").await;
    assert_eq!(get_apps.status, StatusCode::UNAUTHORIZED);

    let auth = "Bearer test-apps-key";
    let start = server
        .request(
            TestServer::client()
                .post(server.url("/v1/apps/comfyui/start"))
                .header("Authorization", auth),
        )
        .await;
    assert_eq!(start.status, StatusCode::NOT_IMPLEMENTED);

    let status = server
        .request(
            TestServer::client()
                .get(server.url("/comfyui/status"))
                .header("Authorization", auth),
        )
        .await;
    assert_eq!(status.status, StatusCode::NOT_IMPLEMENTED);
    assert!(status.text().contains("comfyui unavailable"));

    let list = server
        .request(
            TestServer::client()
                .get(server.url("/v1/apps"))
                .header("Authorization", auth),
        )
        .await;
    assert_eq!(list.status, StatusCode::OK);
    let json: serde_json::Value = list.json().unwrap();
    assert_eq!(json["apps"].as_array().unwrap().len(), 2);
    server.shutdown().await;

    set_manager_for_tests(None);
    set_env_var(KEY_ENV, None);
}

#[tokio::test]
async fn comfyui_start_alias_matches_the_managed_start_branches() {
    const KEY_ENV: &str = "HONKBOX_TEST_APPS_KEY";
    let _slot_serial = SLOT_LOCK.lock().await;
    set_env_var(KEY_ENV, Some("test-apps-key"));
    let manager = Arc::new(
        ManagedAppManager::new(ManagedAppsConfig::default(), None, "http://127.0.0.1:8188")
            .unwrap(),
    );
    set_manager_for_tests(Some(Arc::clone(&manager)));
    let server = TestServer::start(salvo_app::router(&Arc::new(test_app_config()))).await;

    // Same bearer gate as the canonical route: no key, no start.
    let denied = server
        .request(TestServer::client().post(server.url("/comfyui/start")))
        .await;
    assert_eq!(denied.status, StatusCode::UNAUTHORIZED);

    // Disabled app: alias and canonical agree on the honest 501.
    for uri in ["/comfyui/start", "/v1/apps/comfyui/start"] {
        let response = server
            .request(
                TestServer::client()
                    .post(server.url(uri))
                    .header("Authorization", "Bearer test-apps-key"),
            )
            .await;
        assert_eq!(response.status, StatusCode::NOT_IMPLEMENTED, "{uri}");
    }

    // No manager: the alias speaks /comfyui voice, the canonical speaks apps voice.
    set_manager_for_tests(None);
    for (uri, voice) in [
        ("/comfyui/start", "comfyui unavailable"),
        ("/v1/apps/comfyui/start", "managed apps unavailable"),
    ] {
        let response = server
            .request(
                TestServer::client()
                    .post(server.url(uri))
                    .header("Authorization", "Bearer test-apps-key"),
            )
            .await;
        assert_eq!(response.status, StatusCode::NOT_IMPLEMENTED, "{uri}");
        let body = response.text();
        assert!(body.contains(voice), "{uri}");
        let envelope: serde_json::Value =
            serde_json::from_str(&body).expect("openai error envelope");
        assert!(
            envelope["error"]["message"]
                .as_str()
                .is_some_and(|message| message.contains(voice)),
            "{uri}: {body}"
        );
    }

    server.shutdown().await;
    set_env_var(KEY_ENV, None);
}

#[tokio::test]
async fn disabled_app_start_is_a_named_501_even_with_bearer() {
    let manager = Arc::new(
        ManagedAppManager::new(ManagedAppsConfig::default(), None, "http://127.0.0.1:8188")
            .unwrap(),
    );
    let error = manager.start("comfyui").await.unwrap_err();
    assert_eq!(error.status, StatusCode::NOT_IMPLEMENTED);
    assert!(error.message.contains("not enabled"));
}

/// Every typed read route must fail closed without a reachable upstream.
async fn assert_comfyui_501(server: &TestServer) {
    for uri in [
        "/comfyui/status",
        "/comfyui/queue",
        "/comfyui/history/abc",
        "/comfyui/view?filename=out.png",
    ] {
        let response = server
            .request(
                TestServer::client()
                    .get(server.url(uri))
                    .header("Authorization", "Bearer test-apps-key"),
            )
            .await;
        assert_eq!(response.status, StatusCode::NOT_IMPLEMENTED, "{uri}");
    }
}

#[tokio::test]
async fn external_tools_row_without_manager_never_claims_comfyui() {
    const KEY_ENV: &str = "HONKBOX_TEST_APPS_KEY";
    let _slot_serial = SLOT_LOCK.lock().await;
    set_env_var(KEY_ENV, Some("test-apps-key"));
    // An available external-tools row with no installed manager must not
    // advertise a read surface whose handlers have no upstream to call.
    let registry = ToolsRegistry::from_statuses(
        ToolsConfig::default(),
        vec![ToolStatus {
            id: ToolId::ComfyUi,
            version: Some("1.0.0".to_owned()),
            capabilities: Vec::new(),
            devices: Vec::new(),
            unavailable: None,
        }],
    );
    set_registry_for_tests(Some(registry)).await;
    set_manager_for_tests(None);
    let server = TestServer::start(salvo_app::router(&Arc::new(test_app_config()))).await;
    assert_comfyui_501(&server).await;
    server.shutdown().await;
    set_registry_for_tests(None).await;
    set_env_var(KEY_ENV, None);
}

#[tokio::test]
async fn detached_comfyui_status_never_claims_live_availability() {
    const KEY_ENV: &str = "HONKBOX_TEST_APPS_KEY";
    let _slot_serial = SLOT_LOCK.lock().await;
    set_env_var(KEY_ENV, Some("test-apps-key"));
    let registry = ToolsRegistry::from_statuses(
        ToolsConfig::default(),
        vec![ToolStatus {
            id: ToolId::ComfyUi,
            version: Some("1.0.0".to_owned()),
            capabilities: Vec::new(),
            devices: Vec::new(),
            unavailable: None,
        }],
    );
    set_registry_for_tests(Some(registry)).await;
    let manager = Arc::new(
        ManagedAppManager::new(ManagedAppsConfig::default(), None, "http://127.0.0.1:8188")
            .unwrap(),
    );
    set_manager_for_tests(Some(Arc::clone(&manager)));
    let server = TestServer::start(salvo_app::router(&Arc::new(test_app_config()))).await;
    let response = server
        .request(
            TestServer::client()
                .get(server.url("/comfyui/status"))
                .header("Authorization", "Bearer test-apps-key"),
        )
        .await;
    assert_eq!(response.status, StatusCode::OK);
    let json: serde_json::Value = response.json().unwrap();
    assert_eq!(json["available"], false);
    assert_eq!(json["state"], "detached-unverified");
    server.shutdown().await;
    set_manager_for_tests(None);
    set_registry_for_tests(None).await;
    set_env_var(KEY_ENV, None);
}

#[tokio::test]
async fn configured_but_stopped_comfyui_app_is_named_501() {
    const KEY_ENV: &str = "HONKBOX_TEST_APPS_KEY";
    let _slot_serial = SLOT_LOCK.lock().await;
    set_env_var(KEY_ENV, Some("test-apps-key"));
    let dir = scratch("stopped-comfy");
    let file = config::FileApps {
        comfyui: Some(config::FileApp {
            enabled: Some(true),
            launch: Some("installation".into()),
            installation: Some(dir.to_string_lossy().into_owned()),
            ..Default::default()
        }),
        ..Default::default()
    };
    let cfg = config::managed_apps_config(file).unwrap();
    let manager =
        Arc::new(ManagedAppManager::new(cfg, Some(dir), "http://127.0.0.1:8188").unwrap());
    set_manager_for_tests(Some(manager));
    let server = TestServer::start(salvo_app::router(&Arc::new(test_app_config()))).await;
    assert_comfyui_501(&server).await;
    server.shutdown().await;
    set_manager_for_tests(None);
    set_env_var(KEY_ENV, None);
}

async fn post_app(server: &TestServer, path: &str, auth: &str) -> listener::ResponseEnvelope {
    server
        .request(
            TestServer::client()
                .post(server.url(path))
                .header("Authorization", auth),
        )
        .await
}

/// The admin gate on app start/stop (and the `/comfyui/start` alias) is the
/// router's, so a JWT bearer with the `admin` scope passes exactly like the
/// env key; a non-admin JWT gets the middleware's named 403 envelope.
#[tokio::test]
async fn app_admin_routes_accept_jwt_admin_and_reject_non_admin() {
    const KEY_ENV: &str = "HONKBOX_TEST_APPS_KEY";
    const JWT_ENV: &str = "HONKBOX_TEST_APPS_JWT_SECRET";
    let _slot_serial = SLOT_LOCK.lock().await;
    set_env_var(KEY_ENV, Some("test-apps-key"));
    set_env_var(JWT_ENV, Some("apps-jwt-secret"));
    let manager = Arc::new(
        ManagedAppManager::new(ManagedAppsConfig::default(), None, "http://127.0.0.1:8188")
            .unwrap(),
    );
    set_manager_for_tests(Some(Arc::clone(&manager)));
    let mut config = test_app_config();
    config.auth.jwt = crate::config::JwtConfig {
        secret_env: Some(JWT_ENV.to_owned()),
        ..crate::config::JwtConfig::default()
    };
    let server = TestServer::start(salvo_app::router(&Arc::new(config))).await;
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let token = |scope: &str| {
        jsonwebtoken::encode(
            &jsonwebtoken::Header::new(jsonwebtoken::Algorithm::HS256),
            &serde_json::json!({"exp": now + 3600, "scope": scope}),
            &jsonwebtoken::EncodingKey::from_secret(b"apps-jwt-secret"),
        )
        .unwrap()
    };
    let admin = token("admin");
    let rw = token("read write");
    let paths = [
        "/v1/apps/comfyui/start",
        "/v1/apps/comfyui/stop",
        "/comfyui/start",
    ];
    // JWT admin passes the gate; the handler answers its usual branch.
    for path in paths {
        let response = post_app(&server, path, &format!("Bearer {admin}")).await;
        assert_ne!(response.status, StatusCode::UNAUTHORIZED, "{path}");
        assert_ne!(response.status, StatusCode::FORBIDDEN, "{path}");
    }
    // Non-admin JWT: the same named 403 envelope the middleware renders.
    for path in paths {
        let response = post_app(&server, path, &format!("Bearer {rw}")).await;
        assert_eq!(response.status, StatusCode::FORBIDDEN, "{path}");
        let body = response.text();
        assert!(
            body.contains("insufficient_scope") && body.contains("admin"),
            "{path}: {body}"
        );
    }
    // The env key keeps working (the JWT arm is additive).
    for path in paths {
        let response = post_app(&server, path, "Bearer test-apps-key").await;
        assert_ne!(response.status, StatusCode::UNAUTHORIZED, "{path}");
        assert_ne!(response.status, StatusCode::FORBIDDEN, "{path}");
    }
    server.shutdown().await;
    set_manager_for_tests(None);
    set_env_var(KEY_ENV, None);
    set_env_var(JWT_ENV, None);
}
