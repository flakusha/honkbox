#![cfg(unix)]
#![allow(dead_code, unused_variables)]

//! Managed llama-server disk-cache seam (MVP-4, TASK-managed-llama-server-
//! persistent-cache): fake `--help`/`--version` fixtures, one allowlisted
//! flag, private per-generation directories and bounded seam counters.
//! No GPU, model download, network or engine-state parser.

#[path = "../src/admission.rs"]
mod admission;
#[path = "../src/artifacts.rs"]
mod artifacts;
#[path = "../src/catalog.rs"]
mod catalog;
#[path = "../src/config.rs"]
mod config;
#[path = "../src/container.rs"]
mod container;
#[path = "../src/downloads.rs"]
mod downloads;
#[path = "../src/formats.rs"]
mod formats;
#[path = "../src/job_journal.rs"]
mod job_journal;
#[path = "../src/jobs.rs"]
mod jobs;
#[path = "../src/jobs_registry.rs"]
mod jobs_registry;
#[path = "../src/metrics.rs"]
mod metrics;
#[path = "../src/ora.rs"]
mod ora;
#[path = "../src/raster.rs"]
mod raster;
#[path = "../src/routes.rs"]
mod routes;
#[path = "../src/salvo_app.rs"]
mod salvo_app;
#[path = "../src/salvo_middleware.rs"]
mod salvo_middleware;
#[path = "../src/salvo_routes/mod.rs"]
mod salvo_routes;
#[path = "../src/salvo_support.rs"]
mod salvo_support;
#[path = "../src/salvo_version.rs"]
mod salvo_version;
#[path = "../src/svg.rs"]
mod svg;
#[path = "../src/swap.rs"]
mod swap;
#[path = "../src/texture_postprocess.rs"]
mod texture_postprocess;

use std::io::{Read as _, Write as _};
use std::net::TcpListener;
use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use config::ManagedAppsConfig;
use routes::apps::Manager;

static SEQ: AtomicUsize = AtomicUsize::new(0);
/// The residency ledger has one slot per kind; launch tests serialize.
static LEASE_LOCK: std::sync::LazyLock<tokio::sync::Mutex<()>> =
    std::sync::LazyLock::new(|| tokio::sync::Mutex::new(()));

fn scratch(tag: &str) -> PathBuf {
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-llama-cache-{tag}-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn fake_binary(path: &Path, argv_log: &Path, supported: bool) {
    let help = if supported {
        "llama-server 9.9.9 usage: --model FILE --cache-disk DIR --slot-save-auto BOOL"
    } else {
        "llama-server 9.9.8 usage: --model FILE --no-webui"
    };
    std::fs::write(
        path,
        format!(
            "#!/bin/sh\ncase \"$1\" in\n  --version) echo 'llama-server 9.9.9'; exit 0;;\n  --help) echo '{help}'; exit 0;;\nesac\nprintf '%s\\n' \"$@\" > '{}'\nwhile :; do sleep 1; done\n",
            argv_log.display()
        ),
    )
    .unwrap();
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
}

/// Loopback health responder: the fake binary never binds a port itself.
fn health_server(port: u16) {
    let listener = TcpListener::bind(("127.0.0.1", port)).unwrap();
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let mut stream = stream;
            let mut buf = [0_u8; 256];
            let _ = stream.read(&mut buf);
            let body = "ok";
            let _ = stream.write_all(
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                )
                .as_bytes(),
            );
        }
    });
}

fn free_port() -> u16 {
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    listener.local_addr().unwrap().port()
}

async fn start_fake(
    root: &Path,
    data_dir: &Path,
    model: &str,
    opt_in: bool,
    supported: bool,
    argv_log: &Path,
) -> Arc<Manager> {
    // One fake binary per launch: the argv log path is baked into the script,
    // so a reused binary would silently log to the first launch's file.
    let binary = root.join(format!(
        "fake-{}-{}",
        supported,
        argv_log.file_name().unwrap().to_string_lossy()
    ));
    fake_binary(&binary, argv_log, supported);
    let port = free_port();
    health_server(port);
    let mut cfg = ManagedAppsConfig::default();
    cfg.llama_server.enabled = true;
    cfg.llama_server.binary = Some(binary);
    cfg.llama_server.model = Some(PathBuf::from(model));
    cfg.llama_server.port = Some(port);
    cfg.llama_server.health_timeout_secs = 15;
    cfg.llama_server.disk_prompt_cache = opt_in;
    let manager =
        Arc::new(Manager::new(cfg, Some(data_dir.to_path_buf()), "http://127.0.0.1:8188").unwrap());
    manager.start("llama_server").await.unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline {
        if manager
            .status("llama_server")
            .is_some_and(|status| status.state == routes::apps::AppState::Ready)
        {
            return manager;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!(
        "fake llama-server never became ready: {:?}",
        manager.status("llama_server")
    );
}

async fn stop(manager: &Manager) {
    manager.stop("llama_server").await.unwrap();
}

fn argv_of(log: &Path) -> Vec<String> {
    let text = std::fs::read_to_string(log).unwrap_or_default();
    text.lines().map(str::to_owned).collect()
}

fn cache_arg(argv: &[String]) -> Option<PathBuf> {
    let slot = argv.iter().position(|arg| arg == "--cache-disk")?;
    argv.get(slot + 1).map(PathBuf::from)
}

#[allow(clippy::too_many_lines)]
#[tokio::test]
async fn managed_disk_cache_is_verified_bounded_private_and_opt_in() {
    let _guard = LEASE_LOCK.lock().await;
    routes::apps::set_path_for_tests(None);

    let root = scratch("seam");
    let data_dir = root.join("data");
    std::fs::create_dir_all(&data_dir).unwrap();
    // 1. Opt-in + verified help: one allowlisted flag, private generation dir.
    let argv_log = root.join("argv-cold.log");
    let manager = start_fake(
        &root,
        &data_dir,
        "/models/fixture-a.gguf",
        true,
        true,
        &argv_log,
    )
    .await;
    let cold = argv_of(&argv_log);
    let cold_dir = cache_arg(&cold).expect("supported fixture receives --cache-disk");
    assert!(cold_dir.starts_with(data_dir.join("cache").join("llama-server")));
    assert_eq!(cold_dir.file_name().unwrap().to_string_lossy().len(), 16);
    assert!(cold_dir.is_dir());
    let mode = std::fs::metadata(&cold_dir).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o700, "cache directory must be private");
    assert!(
        !cold.iter().any(|arg| arg == "--slot-save-auto"),
        "only the verified allowlisted flag may be passed: {cold:?}"
    );
    stop(&manager).await;

    // 2. Unsupported help: no unknown flag, process still launches.
    let argv_log = root.join("argv-unsupported.log");
    let manager = start_fake(
        &root,
        &data_dir,
        "/models/fixture-a.gguf",
        true,
        false,
        &argv_log,
    )
    .await;
    let plain = argv_of(&argv_log);
    assert!(
        cache_arg(&plain).is_none(),
        "unsupported fixture got a cache flag"
    );
    stop(&manager).await;

    // 3. Default-off: even a supported binary receives no new flag.
    let argv_log = root.join("argv-default.log");
    let manager = start_fake(
        &root,
        &data_dir,
        "/models/fixture-a.gguf",
        false,
        true,
        &argv_log,
    )
    .await;
    assert!(
        cache_arg(&argv_of(&argv_log)).is_none(),
        "cache must not default on"
    );
    stop(&manager).await;

    // 4. Restart with the same model reuses the generation directory.
    let argv_log = root.join("argv-restart.log");
    let manager = start_fake(
        &root,
        &data_dir,
        "/models/fixture-a.gguf",
        true,
        true,
        &argv_log,
    )
    .await;
    assert_eq!(cache_arg(&argv_of(&argv_log)), Some(cold_dir.clone()));
    stop(&manager).await;

    // 5. Another model generation selects a different private directory.
    let argv_log = root.join("argv-next.log");
    let manager = start_fake(
        &root,
        &data_dir,
        "/models/fixture-b.gguf",
        true,
        true,
        &argv_log,
    )
    .await;
    let next_dir = cache_arg(&argv_of(&argv_log)).expect("supported second model");
    assert_ne!(next_dir, cold_dir, "model generation changes the directory");
    assert!(next_dir.is_dir());
    stop(&manager).await;

    let text = metrics::exposition();
    assert!(
        text.contains("honkbox_managed_disk_cache_total{result=\"enabled\"} 2"),
        "cold + new-generation launches: {text}"
    );
    assert!(
        text.contains("honkbox_managed_disk_cache_total{result=\"restart_restore\"} 1"),
        "one pre-existing directory was reused: {text}"
    );
    assert!(
        text.contains("honkbox_managed_disk_cache_total{result=\"unsupported\"} 1"),
        "one unsupported help probe: {text}"
    );
    assert!(
        !text.contains("fixture-a.gguf")
            && !text.contains("fixture-b.gguf")
            && !text.contains("llama-server/"),
        "no model path may reach /metrics: {text}"
    );
}
