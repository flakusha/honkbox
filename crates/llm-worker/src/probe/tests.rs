//! Probe decision-logic tests: fake executors + real `/bin` children.
//! No GPU, no model file — a signal-killed or sleeping child proves the
//! same classification the real probe child gets.

use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

struct FakeExecutor {
    outcome: ProbeOutcome,
    calls: AtomicUsize,
}

impl FakeExecutor {
    fn new(outcome: ProbeOutcome) -> Self {
        Self {
            outcome,
            calls: AtomicUsize::new(0),
        }
    }
}

impl ProbeExecutor for FakeExecutor {
    fn probe(&self, _model: &Path, _layers: u32, _timeout: Duration) -> ProbeOutcome {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.outcome
    }
}

fn prober(outcome: ProbeOutcome) -> (Prober, std::sync::Arc<FakeExecutor>) {
    struct Shared(std::sync::Arc<FakeExecutor>);
    impl ProbeExecutor for Shared {
        fn probe(&self, m: &Path, l: u32, t: Duration) -> ProbeOutcome {
            self.0.probe(m, l, t)
        }
    }
    let fake = std::sync::Arc::new(FakeExecutor::new(outcome));
    (Prober::with_executor(Shared(fake.clone())), fake)
}

#[test]
fn allowed_verdict_is_cached() {
    let (prober, fake) = prober(ProbeOutcome::Allowed);
    let model = Path::new("model.gguf");
    assert_eq!(
        prober.gpu_load_allowed(model, 99, Duration::from_secs(1)),
        ProbeOutcome::Allowed
    );
    assert_eq!(
        prober.gpu_load_allowed(model, 99, Duration::from_secs(1)),
        ProbeOutcome::Allowed
    );
    assert_eq!(fake.calls.load(Ordering::SeqCst), 1);
}

#[test]
fn denied_verdict_is_cached_no_retry_storm() {
    let (prober, fake) = prober(ProbeOutcome::Denied(ProbeFail::Signal));
    let model = Path::new("model.gguf");
    for _ in 0..3 {
        assert_eq!(
            prober.gpu_load_allowed(model, 99, Duration::from_secs(1)),
            ProbeOutcome::Denied(ProbeFail::Signal)
        );
    }
    assert_eq!(fake.calls.load(Ordering::SeqCst), 1);
}

#[test]
fn cpu_only_never_probes() {
    let (prober, fake) = prober(ProbeOutcome::Denied(ProbeFail::Signal));
    assert_eq!(
        prober.gpu_load_allowed(Path::new("m.gguf"), 0, Duration::from_secs(1)),
        ProbeOutcome::Allowed
    );
    assert_eq!(fake.calls.load(Ordering::SeqCst), 0);
}

#[test]
fn different_layer_count_reprobes() {
    let (prober, fake) = prober(ProbeOutcome::Allowed);
    let model = Path::new("model.gguf");
    prober.gpu_load_allowed(model, 99, Duration::from_secs(1));
    prober.gpu_load_allowed(model, 5, Duration::from_secs(1));
    assert_eq!(fake.calls.load(Ordering::SeqCst), 2);
}

#[test]
fn timeout_env_parse_clamps() {
    assert_eq!(
        parse_timeout(None),
        Duration::from_secs(DEFAULT_TIMEOUT_SECS)
    );
    assert_eq!(parse_timeout(Some("0")), Duration::from_secs(1));
    assert_eq!(parse_timeout(Some("99999")), Duration::from_secs(3600));
    assert_eq!(
        parse_timeout(Some(" junk ")),
        Duration::from_secs(DEFAULT_TIMEOUT_SECS)
    );
    assert_eq!(parse_timeout(Some("42")), Duration::from_secs(42));
}

#[cfg(unix)]
fn real(program: &str, args: &[&str]) -> RealExecutor {
    RealExecutor::with_program(
        PathBuf::from(program),
        args.iter().map(ToString::to_string).collect(),
    )
}

#[cfg(unix)]
#[test]
fn real_child_exit_zero_allows() {
    let exec = real("/bin/true", &[]);
    assert_eq!(
        exec.probe(Path::new("m"), 1, Duration::from_secs(10)),
        ProbeOutcome::Allowed
    );
}

#[cfg(unix)]
#[test]
fn real_child_nonzero_denies() {
    let exec = real("/bin/false", &[]);
    assert_eq!(
        exec.probe(Path::new("m"), 1, Duration::from_secs(10)),
        ProbeOutcome::Denied(ProbeFail::ExitNonzero)
    );
}

#[cfg(unix)]
#[test]
fn real_child_signal_denies_as_signal() {
    let exec = real("/bin/sh", &["-c", "kill -SEGV $$"]);
    assert_eq!(
        exec.probe(Path::new("m"), 1, Duration::from_secs(10)),
        ProbeOutcome::Denied(ProbeFail::Signal)
    );
}

#[cfg(unix)]
#[test]
fn real_child_timeout_kills_and_denies() {
    let exec = real("/bin/sleep", &["30"]);
    let start = Instant::now();
    let outcome = exec.probe(Path::new("m"), 1, Duration::from_millis(150));
    assert_eq!(outcome, ProbeOutcome::Denied(ProbeFail::Timeout));
    assert!(start.elapsed() < Duration::from_secs(5));
}

#[test]
fn real_child_spawn_failure_denies() {
    let exec = RealExecutor::with_program(PathBuf::from("/nonexistent/honkbox-probe"), Vec::new());
    assert_eq!(
        exec.probe(Path::new("m"), 1, Duration::from_secs(10)),
        ProbeOutcome::Denied(ProbeFail::Spawn)
    );
}

#[test]
fn depth_env_parse_defaults_zero() {
    assert_eq!(parse_depth(None), 0);
    assert_eq!(parse_depth(Some("1")), 1);
    assert_eq!(parse_depth(Some(" junk ")), 0);
    assert_eq!(parse_depth(Some("-1")), 0);
}

/// Regression (spawn-loop audit 2026-12-18): at depth >= 1 the executor
/// must refuse to spawn AT ALL — proven by a marker file the child
/// would create if it ever ran. Control: depth 0 spawns and marks.
#[cfg(unix)]
fn marker_executor(depth: u32) -> (RealExecutor, PathBuf) {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let marker = honkbox_residency::bucket_dir("probe-depth-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-probe-depth-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::SeqCst)
        ));
    let _ = std::fs::remove_file(&marker);
    let mut exec = RealExecutor::with_program(
        PathBuf::from("/bin/sh"),
        vec!["-c".to_owned(), format!("touch {}", marker.display())],
    );
    exec.depth = depth;
    (exec, marker)
}

#[cfg(unix)]
#[test]
fn depth_one_refuses_spawn_and_never_runs_child() {
    let (exec, marker) = marker_executor(MAX_DEPTH);
    assert_eq!(
        exec.probe(Path::new("m"), 1, Duration::from_secs(10)),
        ProbeOutcome::Denied(ProbeFail::Spawn)
    );
    assert!(!marker.exists(), "probe child ran despite depth guard");
}

#[cfg(unix)]
#[test]
fn depth_zero_spawns_child_control() {
    let (exec, marker) = marker_executor(0);
    assert_eq!(
        exec.probe(Path::new("m"), 1, Duration::from_secs(10)),
        ProbeOutcome::Allowed
    );
    assert!(marker.exists(), "depth-0 control child did not run");
    let _ = std::fs::remove_file(&marker);
}
