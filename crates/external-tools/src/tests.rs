use super::*;
use std::io::Write as _;
use std::net::TcpListener;
use std::sync::mpsc;

/// A fake Blender that reports a version and one Cycles device.
#[cfg(unix)]
const FAKE_BLENDER: &str = r#"#!/bin/sh
if [ "$1" = "--version" ]; then
  echo "Blender 4.2.1 LTS"
  exit 0
fi
echo 'HONKBOX_CYCLES=[{"name":"NVIDIA RTX 4090","type":"CUDA"}]'
"#;

/// A fake Blender that also reports three installed add-ons: a built-in,
/// a free-OSS one and a paid one with an unreadable license.
#[cfg(unix)]
const FAKE_BLENDER_WITH_ADDONS: &str = r#"#!/bin/sh
if [ "$1" = "--version" ]; then
  echo "Blender 4.2.1 LTS"
  exit 0
fi
echo 'HONKBOX_CYCLES=[{"name":"NVIDIA RTX 4090","type":"CUDA"}]'
echo 'HONKBOX_ADDONS={"scripts":"/opt/blender/4.5/scripts","addons":[{"id":"cycles","file":"/opt/blender/4.5/scripts/addons_core/cycles/__init__.py","version":"4.5.0","license":null,"enabled":true},{"id":"honkbox_free","file":"/home/u/.config/blender/4.5/scripts/addons/honkbox_free/__init__.py","version":"1.2.3","license":"GPL-3.0-or-later","enabled":true},{"id":"paid_tool","file":"/home/u/.config/blender/4.5/scripts/addons/paid_tool/__init__.py","version":"2.0","license":"Commercial","enabled":true}],"operators":[]}'
"#;

/// A fake Blender whose version output is unusable.
#[cfg(unix)]
const GARBAGE_BLENDER: &str = "#!/bin/sh\necho 'not blender at all'\n";

/// A fake Blender that never exits (`exec` so the kill reaches the sleep).
#[cfg(unix)]
const HANGING_BLENDER: &str = "#!/bin/sh\nexec sleep 30\n";

/// A fake Blender that fails with a message on stderr.
#[cfg(unix)]
const FAILING_BLENDER: &str = "#!/bin/sh\necho 'blender: fatal error' >&2\nexit 3\n";

/// A fake Blender that answers the version probe but prints no device list.
#[cfg(unix)]
const VERSION_ONLY_BLENDER: &str = r#"#!/bin/sh
if [ "$1" = "--version" ]; then
  echo "Blender 4.2.1 LTS"
  exit 0
fi
echo 'no cycles here'
"#;

/// Per-test scratch directory (unique per test tag and process).
fn scratch_dir(tag: &str) -> PathBuf {
    let dir = honkbox_residency::bucket_dir("external-tools-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-ext-tools-{}-{tag}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    dir
}

/// Write an executable fake Blender and return its path.
#[cfg(unix)]
fn write_fake_blender(tag: &str, script: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let dir = scratch_dir(tag);
    let path = dir.join("blender");
    let tmp = dir.join(format!("blender.tmp.{}", std::process::id()));
    std::fs::write(&tmp, script).expect("fake blender");
    let mut perms = std::fs::metadata(&tmp).expect("stat").permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&tmp, perms).expect("chmod");
    // Rename into place so a concurrent exec never sees a half-written
    // script; the rename carries the mode across.
    std::fs::rename(&tmp, &path).expect("rename");
    path
}

/// Serve one canned response on loopback; returns the base URL.
fn spawn_comfy_mock(status_line: &'static str, body: &'static str) -> (String, mpsc::Sender<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (stop_tx, stop_rx) = mpsc::channel::<()>();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            match stop_rx.try_recv() {
                Ok(()) | Err(mpsc::TryRecvError::Disconnected) => break,
                Err(mpsc::TryRecvError::Empty) => {}
            }
            let Ok(mut stream) = stream else { break };
            let mut buf = [0_u8; 1024];
            let _ = stream.read(&mut buf);
            let response = format!(
                "HTTP/1.1 {status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    (format!("http://{addr}"), stop_tx)
}

/// A `ComfyUI` mock that marks the request as SERVED before answering.
///
/// The marker is the rendezvous point for the concurrency test: a peer
/// that waits for it can only be released while this probe is in flight.
#[cfg(unix)]
fn spawn_comfy_mock_marking_served(marker: &Path) -> (String, mpsc::Sender<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (stop_tx, stop_rx) = mpsc::channel::<()>();
    let marker = marker.to_path_buf();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            if stop_rx.try_recv().is_ok() {
                break;
            }
            let Ok(mut stream) = stream else { break };
            let mut buf = [0_u8; 1024];
            let _ = stream.read(&mut buf);
            std::fs::write(&marker, b"served").expect("served marker");
            let body = r#"{"system":{"comfyui_version":"0.3.40"}}"#;
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    (format!("http://{addr}"), stop_tx)
}

/// Healthy `/system_stats`, broken `/object_info`: the version is known
/// but no workflow node catalog can be proven.
fn spawn_comfy_without_object_info() -> (String, mpsc::Sender<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (stop_tx, stop_rx) = mpsc::channel::<()>();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            match stop_rx.try_recv() {
                Ok(()) | Err(mpsc::TryRecvError::Disconnected) => break,
                Err(mpsc::TryRecvError::Empty) => {}
            }
            let Ok(mut stream) = stream else { break };
            let mut buf = [0_u8; 1024];
            let _ = stream.read(&mut buf);
            let request = String::from_utf8_lossy(&buf);
            let (status_line, body) = if request.contains("GET /object_info") {
                ("500 Internal Server Error", "object info unavailable")
            } else {
                (
                    "200 OK",
                    r#"{"system":{"comfyui_version":"0.3.40"},"devices":[]}"#,
                )
            };
            let response = format!(
                "HTTP/1.1 {status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    (format!("http://{addr}"), stop_tx)
}
/// Healthy `/system_stats`, empty `/object_info`: the version is known
/// but the node catalog proves no workflow nodes.
fn spawn_comfy_with_empty_object_info() -> (String, mpsc::Sender<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (stop_tx, stop_rx) = mpsc::channel::<()>();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            match stop_rx.try_recv() {
                Ok(()) | Err(mpsc::TryRecvError::Disconnected) => break,
                Err(mpsc::TryRecvError::Empty) => {}
            }
            let Ok(mut stream) = stream else { break };
            let mut buf = [0_u8; 1024];
            let _ = stream.read(&mut buf);
            let request = String::from_utf8_lossy(&buf);
            let (status_line, body) = if request.contains("GET /object_info") {
                ("200 OK", "{}")
            } else {
                (
                    "200 OK",
                    r#"{"system":{"comfyui_version":"0.3.40"},"devices":[]}"#,
                )
            };
            let response = format!(
                "HTTP/1.1 {status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    (format!("http://{addr}"), stop_tx)
}

/// A config that never finds a tool (no Blender, no `ComfyUI` server).
fn empty_config() -> Config {
    Config {
        blender_path: Some(PathBuf::from("/nonexistent/honkbox-blender")),
        openscad_path: Some(PathBuf::from("/nonexistent/honkbox-openscad")),
        materialmaker_path: Some(PathBuf::from("/nonexistent/honkbox-materialmaker")),
        sbsrender_path: Some(PathBuf::from("/nonexistent/honkbox-sbsrender")),
        comfyui_url: Some("http://127.0.0.1:1".to_string()),
        llama_server_url: None,
        tesseract_path: Some(PathBuf::from("/nonexistent/honkbox-tesseract")),
        imagemagick_path: None,
        tessdata_dir: None,
        timeout: Duration::from_secs(2),
    }
}

#[test]
fn openscad_defaults_to_path_and_accessor_preserves_override() {
    assert_eq!(Config::default().openscad_path, None);
    let binary = PathBuf::from("/opt/openscad/bin/openscad");
    let registry = Registry::from_statuses(
        Config {
            openscad_path: Some(binary.clone()),
            ..Config::default()
        },
        Vec::new(),
    );
    assert_eq!(registry.openscad_binary(), binary);
    let fallback = Registry::from_statuses(Config::default(), Vec::new());
    assert_eq!(fallback.openscad_binary(), PathBuf::from("openscad"));
}

#[tokio::test]
async fn every_known_tool_is_probed_once() {
    let registry = Registry::discover(empty_config()).await;
    assert_eq!(registry.statuses().len(), ToolId::ALL.len());
    for id in ToolId::ALL {
        assert_eq!(registry.status(id).map(|status| status.id), Some(id));
    }
}

#[tokio::test]
async fn missing_blender_is_reported_as_not_installed() {
    let registry = Registry::discover(empty_config()).await;
    let status = registry.status(ToolId::Blender).expect("blender status");
    assert!(!status.is_available());
    assert_eq!(status.unavailable, Some(Unavailable::NotInstalled));
    assert!(status.version.is_none());
    assert_eq!(status.capabilities, Vec::new());
    assert!(!registry.is_available(ToolId::Blender));
}

#[tokio::test]
async fn unreachable_comfyui_is_reported_as_probe_failed() {
    let registry = Registry::discover(empty_config()).await;
    let status = registry.status(ToolId::ComfyUi).expect("comfyui status");
    assert!(!status.is_available());
    assert!(matches!(
        status.unavailable,
        Some(Unavailable::ProbeFailed(_))
    ));
}

#[cfg(unix)]
#[tokio::test]
async fn blender_probe_reports_version_and_cycles_devices() {
    let bin = write_fake_blender("blender-ok", FAKE_BLENDER);
    let config = Config {
        blender_path: Some(bin),
        ..empty_config()
    };
    let registry = Registry::discover(config).await;
    let status = registry.status(ToolId::Blender).expect("blender status");
    assert!(status.is_available());
    assert_eq!(status.version.as_deref(), Some("4.2.1"));
    assert_eq!(
        status.capabilities,
        vec![Capability::Render, Capability::Cycles]
    );
    assert_eq!(status.devices, vec!["CUDA: NVIDIA RTX 4090".to_string()]);
}

/// Owns only its tag-scoped scratch directory (the fake Blender script):
/// no port, no shared global, no order dependence.
/// The two tool probes must OVERLAP: the fake Blender refuses to finish
/// its probes until the `ComfyUI` mock has served a request, and that can
/// only happen while both probes are in flight. A sequential
/// implementation would time the fake out and report Blender as
/// unavailable.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_tool_probes_run_concurrently() {
    let dir = scratch_dir("concurrent");
    let gate = dir.join("served");
    let script = format!(
        "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then\n  echo \"Blender 4.2.1 LTS\"\n  exit 0\nfi\ni=0\nwhile [ $i -lt 100 ]; do\n  [ -f \"{0}\" ] && break\n  i=$((i+1))\n  sleep 0.1\ndone\n[ -f \"{0}\" ] || exit 1\necho 'HONKBOX_CYCLES=[{{\"name\":\"NVIDIA RTX 4090\",\"type\":\"CUDA\"}}]'\n",
        gate.display()
    );
    let bin = write_fake_blender("gated", &script);
    let (url, _stop) = spawn_comfy_mock_marking_served(&gate);
    let config = Config {
        blender_path: Some(bin),
        comfyui_url: Some(url),
        openscad_path: Some(PathBuf::from("/nonexistent/honkbox-openscad")),
        materialmaker_path: Some(PathBuf::from("/nonexistent/honkbox-materialmaker")),
        sbsrender_path: Some(PathBuf::from("/nonexistent/honkbox-sbsrender")),
        llama_server_url: None,
        tesseract_path: Some(PathBuf::from("/nonexistent/honkbox-tesseract")),
        imagemagick_path: None,
        tessdata_dir: None,
        timeout: Duration::from_secs(30),
    };
    let registry = Registry::discover(config).await;
    let blender = registry.status(ToolId::Blender).expect("blender status");
    assert!(blender.is_available(), "{blender:?}");
    // The payload only exists once the gate opened, so a sequential probe
    // pair (which never overlaps) leaves the device list empty.
    assert_eq!(blender.devices, vec!["CUDA: NVIDIA RTX 4090".to_string()]);
    let comfy = registry.status(ToolId::ComfyUi).expect("comfyui status");
    assert!(comfy.is_available(), "{comfy:?}");
}

#[cfg(unix)]
#[tokio::test]
async fn detect_only_addons_are_recorded_but_never_offered() {
    let bin = write_fake_blender("blender-addons", FAKE_BLENDER_WITH_ADDONS);
    let config = Config {
        blender_path: Some(bin),
        ..empty_config()
    };
    let registry = Registry::discover(config).await;
    let status = registry.status(ToolId::Blender).expect("blender status");
    assert!(status.is_available());
    assert_eq!(
        status.capabilities,
        vec![
            Capability::Render,
            Capability::Cycles,
            Capability::addon("cycles"),
            Capability::addon("honkbox_free"),
        ]
    );
    let paid = registry
        .blender_addons()
        .iter()
        .find(|addon| addon.id == "paid_tool")
        .expect("paid add-on record");
    assert_eq!(paid.tier, AddonTier::PaidDetectOnly);
    assert!(paid.enabled, "the add-on is installed and enabled");
    assert!(!paid.tier.is_callable());
}

#[cfg(unix)]
#[tokio::test]
async fn blender_probe_rejects_unusable_version_output() {
    let bin = write_fake_blender("blender-garbage", GARBAGE_BLENDER);
    let config = Config {
        blender_path: Some(bin),
        ..empty_config()
    };
    let registry = Registry::discover(config).await;
    let status = registry.status(ToolId::Blender).expect("blender status");
    assert!(!status.is_available());
    assert!(matches!(
        status.unavailable,
        Some(Unavailable::ProbeFailed(_))
    ));
}

#[cfg(unix)]
#[tokio::test]
async fn reload_picks_up_a_newly_installed_tool() {
    let path = scratch_dir("reload").join("blender");
    // A recycled pid can hand us a scratch dir that still holds the tool
    // from an earlier run; the test asserts the "missing" state first.
    let _ = std::fs::remove_file(&path);
    let config = Config {
        blender_path: Some(path.clone()),
        ..empty_config()
    };
    let mut registry = Registry::discover(config).await;
    assert_eq!(
        registry
            .status(ToolId::Blender)
            .and_then(|status| status.unavailable.clone()),
        Some(Unavailable::NotInstalled)
    );

    write_fake_blender("reload", FAKE_BLENDER);
    registry.reload().await;
    let status = registry.status(ToolId::Blender).expect("blender status");
    assert!(status.is_available());
    assert_eq!(status.version.as_deref(), Some("4.2.1"));
}

#[tokio::test]
async fn comfyui_probe_reports_version_and_devices() {
    let (url, _stop) = spawn_comfy_mock(
        "200 OK",
        r#"{"system":{"comfyui_version":"0.3.40"},"devices":[{"name":"cuda:0 (NVIDIA RTX 4090)"}]}"#,
    );
    let config = Config {
        comfyui_url: Some(url),
        ..empty_config()
    };
    let registry = Registry::discover(config).await;
    let status = registry.status(ToolId::ComfyUi).expect("comfyui status");
    assert!(status.is_available());
    assert_eq!(status.version.as_deref(), Some("0.3.40"));
    assert_eq!(status.capabilities, vec![Capability::Workflow]);
    assert_eq!(status.devices, vec!["cuda:0 (NVIDIA RTX 4090)".to_string()]);
}

#[cfg(unix)]
#[tokio::test]
async fn blender_probe_times_out_on_a_hanging_tool() {
    let bin = write_fake_blender("blender-hang", HANGING_BLENDER);
    let config = Config {
        blender_path: Some(bin),
        timeout: Duration::from_millis(200),
        ..empty_config()
    };
    let registry = Registry::discover(config).await;
    let status = registry.status(ToolId::Blender).expect("blender status");
    assert!(!status.is_available());
    let Some(Unavailable::ProbeFailed(reason)) = status.unavailable.clone() else {
        panic!("expected a probe failure, got {:?}", status.unavailable);
    };
    assert!(reason.contains("timed out"), "reason was {reason:?}");
}

/// A tool whose direct child exits on schedule but whose backgrounded
/// grandchild inherits the stdout/stderr write ends: the killed probe must
/// still return "timed out" within the deadline + drain grace instead of
/// blocking forever on the pipe drain (RF-F4 for the probe path).
#[cfg(unix)]
#[test]
fn probe_times_out_even_when_a_grandchild_holds_the_pipes() {
    use std::os::unix::fs::PermissionsExt;
    let dir = scratch_dir("grandchild-pipes");
    let script = dir.join("leaky");
    std::fs::write(&script, "#!/bin/sh\nsleep 30 &\nsleep 30\n").expect("script");
    let mut perms = std::fs::metadata(&script).expect("stat").permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&script, perms).expect("chmod");
    let started = Instant::now();
    let err = run_tool_output(&script, &[], Duration::from_millis(300))
        .expect_err("the leaky tool must time out");
    // The bound is the 300 ms deadline plus the 2 s drain grace; the old
    // unbounded join waited for the 30 s grandchild instead.
    assert!(
        started.elapsed() < Duration::from_secs(10),
        "probe hung on the drain threads for {:?}",
        started.elapsed()
    );
    let Unavailable::ProbeFailed(reason) = err else {
        panic!("expected a probe failure, got {err:?}");
    };
    assert!(reason.contains("timed out"), "reason was {reason:?}");
}

/// The shared drain never buffers more than `DRAIN_CAP_BYTES`, no matter
/// how much the tool writes before its deadline kills it.
#[test]
fn drain_caps_buffered_tool_output() {
    let exceeded = u64::try_from(crate::recipe::DRAIN_CAP_BYTES + 4096).expect("cap fits u64");
    let out = crate::recipe::drain(std::io::repeat(b'a').take(exceeded));
    assert_eq!(out.len(), crate::recipe::DRAIN_CAP_BYTES);
    // Output under the cap still passes through untouched.
    let small = crate::recipe::drain(&b"ok"[..]);
    assert_eq!(small, "ok");
}

#[cfg(unix)]
#[tokio::test]
async fn blender_probe_reports_a_failing_exit_status() {
    let bin = write_fake_blender("blender-fail", FAILING_BLENDER);
    let config = Config {
        blender_path: Some(bin),
        ..empty_config()
    };
    let registry = Registry::discover(config).await;
    let status = registry.status(ToolId::Blender).expect("blender status");
    assert!(!status.is_available());
    let Some(Unavailable::ProbeFailed(reason)) = status.unavailable.clone() else {
        panic!("expected a probe failure, got {:?}", status.unavailable);
    };
    assert!(
        reason.contains("blender: fatal error"),
        "the stderr detail must survive, reason was {reason:?}"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn blender_without_a_device_probe_stays_available_without_cycles() {
    let bin = write_fake_blender("blender-no-cycles", VERSION_ONLY_BLENDER);
    let config = Config {
        blender_path: Some(bin),
        ..empty_config()
    };
    let registry = Registry::discover(config).await;
    let status = registry.status(ToolId::Blender).expect("blender status");
    assert!(status.is_available());
    assert_eq!(status.version.as_deref(), Some("4.2.1"));
    assert_eq!(status.capabilities, vec![Capability::Render]);
    assert_eq!(status.devices, Vec::<String>::new());
}

#[tokio::test]
async fn comfyui_server_error_is_reported_as_probe_failed() {
    let (url, _stop) = spawn_comfy_mock("500 Internal Server Error", "{}");
    let config = Config {
        comfyui_url: Some(url),
        ..empty_config()
    };
    let registry = Registry::discover(config).await;
    let status = registry.status(ToolId::ComfyUi).expect("comfyui status");
    assert!(!status.is_available());
    assert!(matches!(
        status.unavailable,
        Some(Unavailable::ProbeFailed(_))
    ));
}

#[tokio::test]
async fn comfyui_invalid_body_is_reported_as_probe_failed() {
    let (url, _stop) = spawn_comfy_mock("200 OK", "not json at all");
    let config = Config {
        comfyui_url: Some(url),
        ..empty_config()
    };
    let registry = Registry::discover(config).await;
    let status = registry.status(ToolId::ComfyUi).expect("comfyui status");
    assert!(!status.is_available());
    assert!(matches!(
        status.unavailable,
        Some(Unavailable::ProbeFailed(_))
    ));
}

#[tokio::test]
async fn comfyui_payload_without_a_version_is_reported_as_probe_failed() {
    let (url, _stop) = spawn_comfy_mock("200 OK", r#"{"system":{}}"#);
    let config = Config {
        comfyui_url: Some(url),
        ..empty_config()
    };
    let registry = Registry::discover(config).await;
    let status = registry.status(ToolId::ComfyUi).expect("comfyui status");
    assert!(!status.is_available());
    assert!(matches!(
        status.unavailable,
        Some(Unavailable::ProbeFailed(_))
    ));
}

#[tokio::test]
async fn comfyui_base_url_with_a_trailing_slash_is_probed_once() {
    let (url, _stop) = spawn_comfy_mock("200 OK", r#"{"system":{"comfyui_version":"0.3.40"}}"#);
    let config = Config {
        comfyui_url: Some(format!("{url}/")),
        ..empty_config()
    };
    let registry = Registry::discover(config).await;
    let status = registry.status(ToolId::ComfyUi).expect("comfyui status");
    assert!(status.is_available());
    assert_eq!(status.version.as_deref(), Some("0.3.40"));
}

#[tokio::test]
async fn comfyui_misconfigured_url_is_reported_as_probe_failed() {
    let config = Config {
        comfyui_url: Some("not-a-url".to_string()),
        ..empty_config()
    };
    let registry = Registry::discover(config).await;
    let status = registry.status(ToolId::ComfyUi).expect("comfyui status");
    assert!(!status.is_available());
    assert!(matches!(
        status.unavailable,
        Some(Unavailable::ProbeFailed(_))
    ));
}

#[tokio::test]
async fn comfyui_without_object_info_never_claims_workflow() {
    let (url, _stop) = spawn_comfy_without_object_info();
    let config = Config {
        comfyui_url: Some(url),
        ..empty_config()
    };
    let registry = Registry::discover(config).await;
    let status = registry.status(ToolId::ComfyUi).expect("comfyui status");
    assert!(!status.is_available());
    assert_eq!(status.capabilities, [] as [Capability; 0]);
    assert!(
        matches!(&status.unavailable, Some(Unavailable::ProbeFailed(reason)) if reason.contains("object_info")),
        "{status:?}"
    );
}
#[tokio::test]
async fn comfyui_with_empty_object_info_never_claims_workflow() {
    let (url, _stop) = spawn_comfy_with_empty_object_info();
    let config = Config {
        comfyui_url: Some(url),
        ..empty_config()
    };
    let registry = Registry::discover(config).await;
    let status = registry.status(ToolId::ComfyUi).expect("comfyui status");
    assert!(!status.is_available());
    assert_eq!(status.capabilities, [] as [Capability; 0]);
    assert!(
        matches!(&status.unavailable, Some(Unavailable::ProbeFailed(reason)) if reason.contains("no workflow nodes")),
        "{status:?}"
    );
}

/// The export token is earned by a passing CLI probe, never by installation
/// alone: a binary without the export flag stays unavailable with no caps.
#[cfg(unix)]
#[tokio::test]
async fn materialmaker_export_requires_a_passing_probe() {
    let exporting = write_fake_blender(
        "materialmaker-export",
        "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo \"Material Maker 1.5\"; exit 0; fi\necho \"usage: material_maker --export-material --target blender -o OUT IN\"\n",
    );
    let registry = Registry::discover(Config {
        materialmaker_path: Some(exporting),
        ..empty_config()
    })
    .await;
    let status = registry
        .status(ToolId::MaterialMaker)
        .expect("materialmaker status");
    assert!(status.is_available(), "{status:?}");
    assert_eq!(status.capabilities, [Capability::MaterialMakerExport]);

    let no_export = write_fake_blender(
        "materialmaker-no-export",
        "#!/bin/sh\necho \"Material Maker 1.5\"\n",
    );
    let registry = Registry::discover(Config {
        materialmaker_path: Some(no_export),
        ..empty_config()
    })
    .await;
    let status = registry
        .status(ToolId::MaterialMaker)
        .expect("materialmaker status");
    assert!(!status.is_available(), "{status:?}");
    assert_eq!(status.capabilities.len(), 0);
}

/// The `Material` capability is earned by a passing CLI probe, never by
/// installation alone: a binary without the `render` entry stays unavailable
/// with no caps (the operator-licensed path: missing binary → `NotInstalled` →
/// the route's named 501).
#[cfg(unix)]
#[tokio::test]
async fn sbsrender_material_requires_a_passing_probe() {
    let rendering = write_fake_blender(
        "sbsrender-render",
        "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo \"sbsrender 2024.1\"; exit 0; fi\necho \"usage: sbsrender render --input IN.sbsar --output OUT.png\"\n",
    );
    let registry = Registry::discover(Config {
        sbsrender_path: Some(rendering),
        ..empty_config()
    })
    .await;
    let status = registry
        .status(ToolId::SbsRender)
        .expect("sbsrender status");
    assert!(status.is_available(), "{status:?}");
    assert_eq!(status.capabilities, [Capability::Material]);
    assert!(registry.is_available(ToolId::SbsRender));

    let no_render = write_fake_blender(
        "sbsrender-no-render",
        "#!/bin/sh\necho \"sbsrender 2024.1\"\n",
    );
    let registry = Registry::discover(Config {
        sbsrender_path: Some(no_render),
        ..empty_config()
    })
    .await;
    let status = registry
        .status(ToolId::SbsRender)
        .expect("sbsrender status");
    assert!(!status.is_available(), "{status:?}");
    assert_eq!(status.capabilities.len(), 0);
}

/// A missing `sbsrender` binary is `NotInstalled` (never a probe failure):
/// the route reports the named 501 and no other tool row changes.
#[tokio::test]
async fn missing_sbsrender_is_not_installed() {
    let registry = Registry::discover(Config {
        sbsrender_path: Some(PathBuf::from("/nonexistent/honkbox-sbsrender")),
        ..empty_config()
    })
    .await;
    let status = registry
        .status(ToolId::SbsRender)
        .expect("sbsrender status");
    assert!(!status.is_available());
    assert_eq!(status.unavailable, Some(Unavailable::NotInstalled));
    assert!(status.version.is_none());
    assert_eq!(status.capabilities, Vec::new());
    assert!(!registry.is_available(ToolId::SbsRender));
}

#[test]
fn missing_ffmpeg_is_not_installed() {
    let bin = scratch_dir("missing-ffmpeg").join("no-such-ffmpeg");
    let status = probe_media_tool(
        ToolId::Ffmpeg,
        Capability::Ffmpeg,
        &bin,
        Duration::from_secs(2),
    );
    assert_eq!(status.id, ToolId::Ffmpeg);
    assert!(!status.is_available());
    assert_eq!(status.unavailable, Some(Unavailable::NotInstalled));
    assert!(status.version.is_none());
    assert_eq!(status.capabilities, Vec::new());
}

#[test]
fn missing_ffprobe_is_not_installed() {
    let bin = scratch_dir("missing-ffprobe").join("no-such-ffprobe");
    let status = probe_media_tool(
        ToolId::Ffprobe,
        Capability::Ffprobe,
        &bin,
        Duration::from_secs(2),
    );
    assert_eq!(status.id, ToolId::Ffprobe);
    assert!(!status.is_available());
    assert_eq!(status.unavailable, Some(Unavailable::NotInstalled));
    assert!(status.version.is_none());
    assert_eq!(status.capabilities, Vec::new());
}

#[cfg(unix)]
#[test]
fn ffmpeg_probe_reports_version_and_capability() {
    let bin = write_fake_blender(
        "ffmpeg-version",
        "#!/bin/sh\nif [ \"$1\" = \"-version\" ]; then\n  echo \"ffmpeg version 7.1.1 Copyright (c) 2000-2025 the FFmpeg developers\"\n  exit 0\nfi\nexit 2\n",
    );
    let status = probe_media_tool(
        ToolId::Ffmpeg,
        Capability::Ffmpeg,
        &bin,
        Duration::from_secs(2),
    );
    assert!(status.is_available(), "{status:?}");
    assert_eq!(status.version.as_deref(), Some("7.1.1"));
    assert_eq!(status.capabilities, vec![Capability::Ffmpeg]);
}

#[cfg(unix)]
#[test]
fn ffprobe_probe_reports_version_and_capability() {
    let bin = write_fake_blender(
        "ffprobe-version",
        "#!/bin/sh\nif [ \"$1\" = \"-version\" ]; then\n  echo \"ffprobe version 7.1.1 Copyright (c) 2000-2025 the FFmpeg developers\"\n  exit 0\nfi\nexit 2\n",
    );
    let status = probe_media_tool(
        ToolId::Ffprobe,
        Capability::Ffprobe,
        &bin,
        Duration::from_secs(2),
    );
    assert!(status.is_available(), "{status:?}");
    assert_eq!(status.version.as_deref(), Some("7.1.1"));
    assert_eq!(status.capabilities, vec![Capability::Ffprobe]);
}
