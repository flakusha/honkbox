//! The supervised Blender run behind `POST /v1/jobs/blender`.
//!
//! The route validated the request; this module owns the PROCESS: the
//! recipe files are written into the job's staging directory, Blender runs
//! under the process supervisor (its own process group, a wall-clock bound,
//! a group-wide teardown) and the whole output bundle is assembled in a
//! FRESH directory via `.part` + fsync + rename. One directory swap publishes
//! every artifact and `manifest.json` together; the terminal record is then
//! written LAST into the bundle with the same atomic helper, so `done` can
//! never appear without a complete manifest behind it.
//!
//! Cancel is bridged into the supervisor token: the whole Blender process
//! group is killed and the GPU lease is released immediately.

use std::path::PathBuf;

use tokio_util::sync::CancellationToken;

use crate::admission::GpuLease;
use crate::job_journal::Journal;
use crate::jobs_registry::JobGuard;

use super::blender::JobPlan;

/// Start the job in the background. The guard moves into the task: the
/// registry entry stays live (and the lease held) until the work ends.
pub(super) fn start(
    plan: JobPlan,
    bundle: PathBuf,
    binary: PathBuf,
    token: CancellationToken,
    lease: GpuLease,
    guard: JobGuard,
    journal: Journal,
) {
    #[cfg(unix)]
    {
        tokio::task::spawn_blocking(move || {
            let _guard = guard;
            run::run(plan, bundle, binary, token, lease, journal);
        });
    }
    #[cfg(not(unix))]
    {
        // Unreachable: the route's platform gate answers 501 first. The
        // values are dropped so nothing leaks (the guard unregisters the
        // job, the lease frees the slot).
        drop((plan, bundle, binary, token, lease, guard, journal));
    }
}

/// The unix implementation: the process supervisor owns the process group
/// (and with it the teardown that leaves no orphan process behind).
#[cfg(unix)]
#[path = "blender_exec/errors.rs"]
mod errors;
#[cfg(unix)]
#[path = "blender_exec/publish.rs"]
mod publish;
#[cfg(unix)]
#[path = "blender_exec/run.rs"]
mod run;

/// Test-only access to the publication seam. The integration test drives
/// the exact production path with fault injection at each promotion step.
#[cfg(all(test, unix))]
pub(crate) mod test_support {
    // Used by the integration-test binary; the unit-test build reaches
    // these items through `super::*` instead.
    #[allow(unused_imports)]
    pub(crate) use super::errors::Outcome;
    #[allow(unused_imports)]
    pub(crate) use super::publish::{PublishStep, publish};
}
