//! Process-isolated GPU-load probe (P1, user decision 2026-12-18).
//!
//! At the `d3178706` llama.cpp pin a Vulkan model load can hard-crash
//! (SIGSEGV in `load_tensors`) instead of failing cleanly. An actively
//! running server must never die from that: before any in-process GPU
//! load, [`gpu_load_allowed`] runs the real load in a CHILD process
//! (this same executable, env-triggered — see `probe_child_requested`).
//! Child crash/nonzero/timeout/spawn-failure ⇒ denied, cached for the
//! process lifetime, and the caller falls back to CPU. The server keeps
//! serving; it never takes the signal.

use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

/// Env trigger naming the model the probe child must load.
pub const PROBE_MODEL_ENV: &str = "HONKBOX_LLM_PROBE_MODEL";
/// Env trigger carrying the GPU-layer count for the probe child load.
pub const PROBE_LAYERS_ENV: &str = "HONKBOX_LLM_PROBE_N_GPU_LAYERS";
const TIMEOUT_ENV: &str = "HONKBOX_LLM_PROBE_TIMEOUT_SECS";
/// Recursion depth marker propagated to probe children. SPAWNING IS
/// REFUSED at depth >= 1: a probe child must never spawn a grandchild.
/// This is the hard wall behind the structural bypass (`probe_load`
/// calls `load_inner`, never the gate) — it also breaks the classic
/// test-harness shape where `current_exe` under `cargo test` is the
/// test binary and a naive spawn would re-run the suite recursively.
pub const DEPTH_ENV: &str = "HONKBOX_LLM_PROBE_DEPTH";
/// Maximum probe nesting. Absent/garbage depth parses as 0.
const MAX_DEPTH: u32 = 1;
/// Default probe budget, seconds. A cold GPU load of a large GGUF
/// (device alloc + weight upload) is minutes-scale on a slow disk;
/// 180s bounds a hung child without starving a legitimately slow load.
pub const DEFAULT_TIMEOUT_SECS: u64 = 180;
/// Child stdout/stderr drain cap per stream; beyond it bytes are
/// discarded. Output is never logged or returned to callers.
const DRAIN_CAP: u64 = 64 * 1024;
/// Env vars the probe child may inherit. Everything else (including any
/// `honkbox.env` secrets loaded into this process) is stripped via
/// `env_clear`: the child needs a loader path and the operator's GPU
/// visibility choice, nothing secret-bearing.
const CHILD_ENV_KEEP: [&str; 5] = [
    "PATH",
    "HOME",
    "LD_LIBRARY_PATH",
    "GGML_VK_VISIBLE_DEVICES",
    "HONKBOX_LLAMA_LOG",
];

/// Why a probe denied the GPU load. Carries no child output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProbeFail {
    /// Child exited nonzero.
    ExitNonzero,
    /// Child was killed by a signal (the crash this probe exists for).
    Signal,
    /// Child could not be spawned.
    Spawn,
    /// Child exceeded the probe timeout and was killed.
    Timeout,
}

/// Probe verdict for one (model, `n_gpu_layers`) pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProbeOutcome {
    /// Child load succeeded; in-process GPU load is allowed.
    Allowed,
    /// Child failed; GPU load denied for this model/config (CPU fallback).
    Denied(ProbeFail),
}

/// Runs one probe child. Injectable so tests use fake children
/// (`/bin/true`, `/bin/false`, a signalling script) with no GPU/model.
pub trait ProbeExecutor: Send + Sync {
    /// Run one isolated load attempt under `timeout` and classify it.
    fn probe(&self, model: &Path, n_gpu_layers: u32, timeout: Duration) -> ProbeOutcome;
}

/// Default executor: spawn `program` (default: this executable) with the
/// probe env trigger under `env_clear` + whitelist, drain output bounded,
/// poll with deadline, kill on timeout.
pub struct RealExecutor {
    program: PathBuf,
    args: Vec<String>,
    /// [`DEPTH_ENV`] value captured at construction. `probe()` refuses
    /// to spawn at `>= MAX_DEPTH`.
    depth: u32,
}

impl RealExecutor {
    /// Executor spawning this executable as the probe child.
    pub fn new() -> Self {
        Self {
            program: std::env::current_exe().unwrap_or_else(|_| PathBuf::from("honkbox")),
            args: Vec::new(),
            depth: probe_depth(),
        }
    }

    /// Test seam: spawn an arbitrary program instead of this executable.
    #[must_use]
    pub fn with_program(program: PathBuf, args: Vec<String>) -> Self {
        Self {
            program,
            args,
            depth: probe_depth(),
        }
    }
}

impl Default for RealExecutor {
    fn default() -> Self {
        Self::new()
    }
}

fn drain(stream: Option<impl Read + Send + 'static>) -> Option<std::thread::JoinHandle<()>> {
    stream.map(|mut s| {
        std::thread::spawn(move || {
            let mut capped = s.by_ref().take(DRAIN_CAP);
            let mut buf = [0u8; 4096];
            while matches!(capped.read(&mut buf), Ok(n) if n > 0) {}
        })
    })
}

impl ProbeExecutor for RealExecutor {
    fn probe(&self, model: &Path, n_gpu_layers: u32, timeout: Duration) -> ProbeOutcome {
        // Hard recursion wall: a probe child (depth >= MAX_DEPTH) never
        // spawns. Denied(Spawn) keeps the caller on the CPU fallback.
        if self.depth >= MAX_DEPTH {
            return ProbeOutcome::Denied(ProbeFail::Spawn);
        }
        let mut cmd = Command::new(&self.program);
        cmd.args(&self.args)
            .env_clear()
            .env(PROBE_MODEL_ENV, model)
            .env(PROBE_LAYERS_ENV, n_gpu_layers.to_string())
            .env(DEPTH_ENV, (self.depth + 1).to_string())
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        for keep in CHILD_ENV_KEEP {
            if let Some(value) = std::env::var_os(keep) {
                cmd.env(keep, value);
            }
        }
        let Ok(mut child) = cmd.spawn() else {
            return ProbeOutcome::Denied(ProbeFail::Spawn);
        };
        let drains = [drain(child.stdout.take()), drain(child.stderr.take())];
        let deadline = Instant::now() + timeout;
        let outcome = loop {
            match child.try_wait() {
                Ok(Some(status)) => {
                    #[cfg(unix)]
                    let killed = {
                        use std::os::unix::process::ExitStatusExt as _;
                        status.signal().is_some()
                    };
                    #[cfg(not(unix))]
                    let killed = status.code().is_none();
                    break if status.success() {
                        ProbeOutcome::Allowed
                    } else if killed {
                        ProbeOutcome::Denied(ProbeFail::Signal)
                    } else {
                        ProbeOutcome::Denied(ProbeFail::ExitNonzero)
                    };
                }
                Ok(None) if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(25));
                }
                Ok(None) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    break ProbeOutcome::Denied(ProbeFail::Timeout);
                }
                Err(_) => break ProbeOutcome::Denied(ProbeFail::Spawn),
            }
        };
        // The kill/wait above ends the child, which closes its pipe write
        // ends and lets both drain threads hit EOF on their own. Joining
        // would wait for pipe EOF anyway — and would block FOREVER if the
        // child left its pipe fds open in a surviving grandchild, past the
        // timeout this function promises. Drop the handles instead; the
        // threads are detached and die at EOF.
        drop(drains);
        outcome
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ProbeKey {
    model: PathBuf,
    n_gpu_layers: u32,
}

/// Serialized, double-checked probe cache. One probe runs at a time
/// (the residency lease is single-GPU; parallel requests must not spawn
/// competing children), and each verdict is cached for the process
/// lifetime — a denied model is never re-probed per request.
pub struct Prober {
    executor: Box<dyn ProbeExecutor>,
    cache: Mutex<HashMap<ProbeKey, ProbeOutcome>>,
    lock: Mutex<()>,
}

impl Prober {
    /// Prober spawning real probe children (this executable).
    pub fn new() -> Self {
        Self::with_executor(RealExecutor::new())
    }

    /// Prober over an injected executor (test seam).
    pub fn with_executor(executor: impl ProbeExecutor + 'static) -> Self {
        Self {
            executor: Box::new(executor),
            cache: Mutex::new(HashMap::new()),
            lock: Mutex::new(()),
        }
    }

    /// CPU-only loads (`n_gpu_layers == 0`) never probe.
    pub fn gpu_load_allowed(
        &self,
        model: &Path,
        n_gpu_layers: u32,
        timeout: Duration,
    ) -> ProbeOutcome {
        if n_gpu_layers == 0 {
            return ProbeOutcome::Allowed;
        }
        // Inside a probe child (trigger env present) never spawn again.
        // Structural bypass (`probe_load` skips the gate) already keeps
        // the real child off this path; this covers the test-harness
        // shape where the child re-runs code that calls the gate. The
        // synthetic denial is deliberately NOT cached.
        if probe_child_requested() {
            return ProbeOutcome::Denied(ProbeFail::Spawn);
        }
        let key = ProbeKey {
            model: std::fs::canonicalize(model).unwrap_or_else(|_| model.to_path_buf()),
            n_gpu_layers,
        };
        if let Some(hit) = self.cache.lock().unwrap().get(&key).copied() {
            return hit;
        }
        let _guard = self.lock.lock().unwrap();
        if let Some(hit) = self.cache.lock().unwrap().get(&key).copied() {
            return hit;
        }
        let outcome = self.executor.probe(model, n_gpu_layers, timeout);
        if let ProbeOutcome::Denied(kind) = outcome {
            tracing::warn!(
                model = %model.display(),
                n_gpu_layers,
                failure = ?kind,
                "isolated GPU load probe denied; falling back to CPU for this model/config"
            );
        }
        self.cache.lock().unwrap().insert(key, outcome);
        outcome
    }
}

impl Default for Prober {
    fn default() -> Self {
        Self::new()
    }
}

static GLOBAL: LazyLock<Prober> = LazyLock::new(Prober::new);

/// Process-global gate used by `LlamaCppLlm::load`.
pub fn gpu_load_allowed(model: &Path, n_gpu_layers: u32) -> ProbeOutcome {
    GLOBAL.gpu_load_allowed(model, n_gpu_layers, probe_timeout())
}

/// Probe budget from `HONKBOX_LLM_PROBE_TIMEOUT_SECS`, clamped to
/// 1..=3600 seconds; default [`DEFAULT_TIMEOUT_SECS`].
pub fn probe_timeout() -> Duration {
    parse_timeout(std::env::var(TIMEOUT_ENV).ok().as_deref())
}

/// Current probe nesting from [`DEPTH_ENV`] (absent/garbage = 0).
/// Captured once per executor construction; never mutated in-process.
fn probe_depth() -> u32 {
    parse_depth(std::env::var(DEPTH_ENV).ok().as_deref())
}

fn parse_depth(raw: Option<&str>) -> u32 {
    raw.and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(0)
}

fn parse_timeout(raw: Option<&str>) -> Duration {
    let secs = raw
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_TIMEOUT_SECS)
        .clamp(1, 3600);
    Duration::from_secs(secs)
}

/// True in a probe child: the env trigger is set. Checked by the server
/// binary before clap/env-file/serve setup, so a child never serves.
pub fn probe_child_requested() -> bool {
    std::env::var_os(PROBE_MODEL_ENV).is_some()
}

fn probe_child_target() -> Option<(PathBuf, u32)> {
    let model = PathBuf::from(std::env::var_os(PROBE_MODEL_ENV)?);
    let layers = std::env::var(PROBE_LAYERS_ENV)
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(0);
    Some((model, layers))
}

/// Probe-child entry: run the REAL in-process GPU load directly (the
/// child exists so its crash is contained). Returns a process exit code:
/// 0 = load succeeded, 1 = load refused, 2 = malformed trigger. A
/// SIGSEGV in the load kills this child by signal instead of returning.
pub fn run_probe_child() -> i32 {
    let Some((model, layers)) = probe_child_target() else {
        return 2;
    };
    match crate::backend::probe_load(&model, layers) {
        Ok(()) => 0,
        Err(_) => 1,
    }
}

#[cfg(test)]
mod tests;
