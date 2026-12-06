use super::*;

fn dir(tag: &str) -> PathBuf {
    let path = crate::scratch_dir(&format!("external-process-{tag}")).expect("scratch dir");
    let _ = std::fs::remove_dir_all(&path);
    std::fs::create_dir_all(&path).expect("create");
    path
}

#[cfg(unix)]
fn fake(tag: &str, body: &str) -> (PathBuf, PathBuf) {
    use std::os::unix::fs::PermissionsExt;
    let root = dir(tag);
    let bin = root.join("tool");
    std::fs::write(&bin, body).expect("write fake tool");
    std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).expect("chmod");
    (bin, root)
}

#[cfg(unix)]
fn request(binary: PathBuf, cwd: PathBuf, deadline: Duration) -> RunRequest {
    RunRequest {
        binary,
        args: vec!["--unit".to_owned(), "1".to_owned()],
        cwd,
        deadline,
        cancel: None,
    }
}

#[test]
fn an_absent_binary_is_unavailable_by_name() {
    let root = dir("absent");
    let missing = root.join("realesrgan-ncnn-vulkan");
    let error = run(
        &request(missing.clone(), root, Duration::from_secs(1)),
        &AtomicBool::new(false),
    )
    .expect_err("no binary");
    assert!(matches!(error, ProcessError::Unavailable(_)), "{error}");
    assert!(
        error.to_string().contains("realesrgan-ncnn-vulkan"),
        "{error}"
    );
}

#[cfg(unix)]
#[test]
fn a_success_records_argv_stdout_and_status() {
    let (bin, root) = fake("success", "#!/bin/sh\necho \"args:$*\"\n");
    let result = run(
        &request(bin, root, Duration::from_secs(5)),
        &AtomicBool::new(false),
    )
    .expect("fake run");
    assert!(result.ok(), "{result:?}");
    assert_eq!(result.status, Some(0));
    assert!(
        result.stdout.contains("args:--unit 1"),
        "{:?}",
        result.stdout
    );
    assert!(result.argv.iter().any(|arg| arg == "--unit"));
}

#[cfg(unix)]
#[test]
fn a_deadline_kills_the_whole_process_group() {
    let (bin, root) = fake("deadline", "#!/bin/sh\nexec sleep 30\n");
    let started = Instant::now();
    let result = run(
        &request(bin, root, Duration::from_millis(250)),
        &AtomicBool::new(false),
    )
    .expect("supervised run");
    assert!(result.timed_out, "{result:?}");
    assert!(started.elapsed() < Duration::from_secs(5));
}

#[cfg(unix)]
#[test]
fn cancel_writes_the_marker_at_the_next_boundary() {
    let (bin, root) = fake(
        "cancel",
        "#!/bin/sh\nwhile [ ! -f cancel ]; do sleep 0.02; done\necho stopped\n",
    );
    let mut req = request(bin, root.clone(), Duration::from_secs(5));
    req.cancel = Some(root.join("cancel"));
    let flag = std::sync::Arc::new(AtomicBool::new(false));
    let writer = flag.clone();
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(120));
        writer.store(true, Ordering::Release);
    });
    let result = run(&req, &flag).expect("supervised run");
    assert!(result.cancelled, "{result:?}");
    assert!(req.cancel.expect("marker").is_file());
}
