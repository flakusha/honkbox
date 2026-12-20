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
fn cancel_kills_the_group_long_before_the_deadline() {
    // Sleeper that never reads the marker: only a real group kill stops it
    // well before the 30 s deadline (marker-only semantics would run to it).
    let (bin, root) = fake("cancel", "#!/bin/sh\nexec sleep 30\n");
    let mut req = request(bin, root.clone(), Duration::from_secs(30));
    req.cancel = Some(root.join("cancel"));
    let flag = std::sync::Arc::new(AtomicBool::new(false));
    let writer = flag.clone();
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(120));
        writer.store(true, Ordering::Release);
    });
    let started = Instant::now();
    let result = run(&req, &flag).expect("supervised run");
    let elapsed = started.elapsed();
    assert!(result.cancelled && !result.timed_out, "{result:?}");
    assert!(
        req.cancel.expect("marker").is_file(),
        "marker still written"
    );
    assert!(
        elapsed < Duration::from_secs(5),
        "cancel must kill fast, not at the deadline: {elapsed:?}"
    );
}

#[cfg(unix)]
#[test]
fn a_child_ignoring_sigterm_is_still_killed_by_the_deadline() {
    // The group SIGTERM is ignored (the ignored disposition survives the
    // exec), so only the bounded grace + SIGKILL can stop it.
    let (bin, root) = fake("ignore-term", "#!/bin/sh\ntrap '' TERM\nexec sleep 30\n");
    let started = Instant::now();
    let result = run(
        &request(bin, root, Duration::from_millis(250)),
        &AtomicBool::new(false),
    )
    .expect("supervised run");
    let elapsed = started.elapsed();
    assert!(result.timed_out, "{result:?}");
    assert!(
        elapsed < Duration::from_secs(15),
        "grace + SIGKILL must bound a TERM-ignoring child: {elapsed:?}"
    );
}

#[cfg(unix)]
#[test]
fn a_child_flooding_the_pipe_still_completes() {
    // More than one pipe buffer on stdout: without the concurrent drain
    // threads the child would block on a full pipe and hit the deadline.
    let (bin, root) = fake("flood", "#!/bin/sh\nyes x | head -c 1048576\n");
    let result = run(
        &request(bin, root, Duration::from_secs(10)),
        &AtomicBool::new(false),
    )
    .expect("supervised run");
    assert!(result.ok(), "{result:?}");
    assert_eq!(result.stdout.len(), 1_048_576);
}
#[cfg(unix)]
#[test]
fn a_grandchild_holding_the_pipe_cannot_hang_past_the_deadline() {
    // RF-F4: the grandchild inherits stdout and keeps the pipe open after
    // the direct child dies. The group kill plus the bounded drain join
    // must still return within deadline + grace + margin.
    let (bin, root) = fake("grandchild", "#!/bin/sh\nsleep 30 &\nwait\n");
    let started = Instant::now();
    let result = run(
        &request(bin, root, Duration::from_millis(800)),
        &AtomicBool::new(false),
    )
    .expect("supervised run");
    let elapsed = started.elapsed();
    assert!(result.timed_out, "{result:?}");
    assert!(
        elapsed < Duration::from_secs(15),
        "deadline+grace+bounded-join must bound the run: {elapsed:?}"
    );
}

#[cfg(unix)]
#[test]
fn a_child_writing_past_pipe_capacity_still_completes() {
    // 1 MiB is far past the OS pipe buffer: without the drain threads the
    // child would block in write() and never exit before the deadline.
    let (bin, root) = fake("pipe-capacity", "#!/bin/sh\nyes | head -c 1048576\n");
    let result = run(
        &request(bin, root, Duration::from_secs(10)),
        &AtomicBool::new(false),
    )
    .expect("supervised run");
    assert!(!result.timed_out, "{result:?}");
    assert_eq!(result.stdout.len(), 1_048_576);
}

#[cfg(unix)]
#[test]
fn a_child_ignoring_sigterm_still_returns_bounded_after_the_deadline() {
    // SIG_IGN survives `exec`, so the sleeper ignores TERM; only the grace
    // expiry + SIGKILL can end it. The run must still be bounded.
    let (bin, root) = fake("ignore-term", "#!/bin/sh\ntrap '' TERM\nexec sleep 30\n");
    let started = Instant::now();
    let result = run(
        &request(bin, root, Duration::from_millis(250)),
        &AtomicBool::new(false),
    )
    .expect("supervised run");
    let elapsed = started.elapsed();
    assert!(result.timed_out, "{result:?}");
    assert!(
        elapsed < Duration::from_secs(15),
        "deadline+grace+kill must bound a TERM-ignoring child: {elapsed:?}"
    );
}

// --- R2-7 ownership guard: pure predicate tests, no processes spawned ---

#[test]
fn guard_accepts_a_matching_record() {
    let expected = ProcIdentity {
        pgrp: 4_711,
        argv0: "/opt/tools/upscaler".to_owned(),
        start_ticks: 123_456,
    };
    let live = expected.clone();
    assert!(group_is_child(Some(&live), 4_711, &expected));
}

#[test]
fn guard_accepts_an_empty_argv0() {
    // A zombie (exited, not yet reaped by us) has an empty cmdline; its pid
    // cannot have been recycled while we hold it, so pgrp + starttime alone
    // prove ownership.
    let expected = ProcIdentity {
        pgrp: 4_711,
        argv0: "/opt/tools/upscaler".to_owned(),
        start_ticks: 123_456,
    };
    let live = ProcIdentity {
        pgrp: 4_711,
        argv0: String::new(),
        start_ticks: 123_456,
    };
    assert!(group_is_child(Some(&live), 4_711, &expected));
}

#[test]
fn guard_rejects_a_changed_start_time() {
    // A recycled pid keeps nothing: even a same-argv same-group owner with a
    // different scheduler start time must fail the guard.
    let expected = ProcIdentity {
        pgrp: 4_711,
        argv0: "/opt/tools/upscaler".to_owned(),
        start_ticks: 123_456,
    };
    let live = ProcIdentity {
        pgrp: 4_711,
        argv0: "/opt/tools/upscaler".to_owned(),
        start_ticks: 654_321,
    };
    assert!(!group_is_child(Some(&live), 4_711, &expected));
}

#[test]
fn guard_rejects_a_changed_argv() {
    let expected = ProcIdentity {
        pgrp: 4_711,
        argv0: "/opt/tools/upscaler".to_owned(),
        start_ticks: 123_456,
    };
    let live = ProcIdentity {
        pgrp: 4_711,
        argv0: "/usr/bin/other-binary".to_owned(),
        start_ticks: 123_456,
    };
    assert!(!group_is_child(Some(&live), 4_711, &expected));
}

#[test]
fn guard_rejects_a_missing_record() {
    // Fail closed: no procfs record (child already gone, or unparsable)
    // means the group signal is skipped.
    let expected = ProcIdentity {
        pgrp: 4_711,
        argv0: "/opt/tools/upscaler".to_owned(),
        start_ticks: 123_456,
    };
    assert!(!group_is_child(None, 4_711, &expected));
}
