//! Process-wide managed-app slot and the validated `ComfyUI` upstream/probe.
#[allow(clippy::wildcard_imports)] // split facade shares the parent route imports
use super::*;

/// The installed manager. `None` until `main` (or a test harness) installs it.
static MANAGER: OnceLock<Mutex<Option<Arc<Manager>>>> = OnceLock::new();

fn slot() -> &'static Mutex<Option<Arc<Manager>>> {
    MANAGER.get_or_init(|| Mutex::new(None))
}

fn lock(slot: &'static Mutex<Option<Arc<Manager>>>) -> MutexGuard<'static, Option<Arc<Manager>>> {
    slot.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Install the process-wide manager (called once at serve startup).
#[allow(dead_code)] // `#[path]` test harnesses may omit this
pub(crate) fn install_manager(manager: Arc<Manager>) {
    *lock(slot()) = Some(manager);
}

/// Test-only swap: restore `None` in teardown so parallel suites stay isolated.
#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn set_manager_for_tests(manager: Option<Arc<Manager>>) {
    *lock(slot()) = manager;
}

pub(crate) fn manager() -> Option<Arc<Manager>> {
    lock(slot()).clone()
}

/// Read-route upstream. `None` unless a manager is installed with a validated
/// loopback URL and bounded client — `Manager::new` rejects anything else.
pub(crate) fn comfy_upstream() -> Option<Arc<Manager>> {
    let manager = manager()?;
    (!manager.comfyui_url().is_empty()).then_some(manager)
}

/// Upstream only when the probe also proves the typed surface can serve.
pub(crate) fn comfy_ready_upstream() -> Option<Arc<Manager>> {
    comfy_probe()?;
    comfy_upstream()
}

/// Map a manager snapshot to the additive wire DTO (no paths in the failure
/// Probe truth: managed readiness when declared, otherwise the cached
/// external-tools row. A detached row proves only startup reachability, so it
/// is reported `detached-unverified` and never claims live availability.
pub(crate) type ComfyProbe = (String, String, Vec<String>, Option<String>, bool);

pub(crate) fn comfy_probe() -> Option<ComfyProbe> {
    let manager = comfy_upstream()?;
    if manager.configured("comfyui") {
        if !manager.ready("comfyui") {
            return None;
        }
        let status = manager.status("comfyui")?;
        return Some((
            "managed".to_owned(),
            "ready".to_owned(),
            vec!["workflow".to_owned()],
            status.version,
            true,
        ));
    }
    let row = super::super::external_tools::external_tools_capability()
        .tools
        .into_iter()
        .find(|tool| tool.id == "comfyui")?;
    if !row.available {
        return None;
    }
    Some((
        "external-tools".to_owned(),
        "detached-unverified".to_owned(),
        row.capabilities,
        row.version,
        false,
    ))
}
