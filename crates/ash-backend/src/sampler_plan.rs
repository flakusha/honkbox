//! Pure sampler → kernel planning for the Ash SD path.
//!
//! Wire sampler/scheduler names resolve here to one of the landed step
//! kernels and the sigma grid it consumes. No device, checkpoint payload or
//! vendored diffusion-rs stack is involved: [`SamplerPlan::sigma_grid`] takes
//! the checkpoint alpha table from the caller. `generate` is the only
//! consumer; a name without a callable kernel is refused here instead of
//! being silently replaced by another sampler.

use crate::sigma_schedule::{SigmaError, SigmaScheduleKind, get_sigmas};
use std::fmt;

/// Last discrete timestep of the SD 1.x alpha table.
const TIMESTEP_MAX: usize = 999;

/// Sidecar id of the unchanged DDIM/discrete path.
pub const ASH_SD_DDIM_KERNEL: &str = "ash-sd:ddim-discrete";

/// A request that cannot be mapped to a callable Ash kernel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SamplerPlanError {
    /// The named sampler or scheduler has no landed kernel.
    MissingKernel(String),
    /// The checkpoint alpha table cannot produce a sigma grid.
    InvalidAlphas(String),
}

impl fmt::Display for SamplerPlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingKernel(message) | Self::InvalidAlphas(message) => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for SamplerPlanError {}

/// The step kernels that can be dispatched today.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SamplerKernel {
    /// Existing eta=0 DDIM GPU step; kept byte-identical for the default row.
    Ddim,
    /// Host ancestral Euler step over a sigma grid.
    EulerA,
    /// Host DPM++ 2M step over a sigma grid.
    Dpmpp2m,
}

impl SamplerKernel {
    /// Stable sidecar id for this kernel on `schedule`.
    #[must_use]
    pub fn executed_kernel(self, schedule: SigmaScheduleKind) -> &'static str {
        match (self, schedule) {
            (Self::Ddim, _) => ASH_SD_DDIM_KERNEL,
            (Self::EulerA, SigmaScheduleKind::Discrete) => "ash-sd:euler-a-discrete",
            (Self::EulerA, SigmaScheduleKind::Karras) => "ash-sd:euler-a-karras",
            (Self::EulerA, SigmaScheduleKind::Exponential) => "ash-sd:euler-a-exponential",
            (Self::Dpmpp2m, SigmaScheduleKind::Discrete) => "ash-sd:dpmpp-2m-discrete",
            (Self::Dpmpp2m, SigmaScheduleKind::Karras) => "ash-sd:dpmpp-2m-karras",
            (Self::Dpmpp2m, SigmaScheduleKind::Exponential) => "ash-sd:dpmpp-2m-exponential",
        }
    }
}

/// One resolved request: a callable kernel, its sigma grid kind and step count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SamplerPlan {
    kernel: SamplerKernel,
    schedule: SigmaScheduleKind,
    steps: u32,
}

impl SamplerPlan {
    /// Kernel this request dispatches.
    #[must_use]
    pub fn kernel(&self) -> SamplerKernel {
        self.kernel
    }

    /// Sigma grid kind consumed by the host step functions.
    #[must_use]
    pub fn schedule(&self) -> SigmaScheduleKind {
        self.schedule
    }

    /// Sidecar id of the kernel that will actually run.
    #[must_use]
    pub fn executed_kernel(&self) -> &'static str {
        self.kernel.executed_kernel(self.schedule)
    }

    /// Build the sigma grid from the checkpoint's cumulative alphas.
    ///
    /// `sigma(t) = sqrt((1 - alpha_t) / alpha_t)`; discrete grids map t
    /// through the caller's alpha table, Karras/exponential grids use its
    /// endpoints. The grid ends in the terminal zero.
    // ponytail: alphas are small host tables; the cast below is a clamped index.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    pub fn sigma_grid(&self, alphas: &[f32]) -> Result<Vec<f32>, SamplerPlanError> {
        if alphas.len() <= TIMESTEP_MAX {
            return Err(SamplerPlanError::InvalidAlphas(format!(
                "checkpoint alpha table has {} entries, need {}",
                alphas.len(),
                TIMESTEP_MAX + 1
            )));
        }
        let to_sigma = |t: f32| -> f32 {
            let index = (t.round().max(0.0) as usize).min(TIMESTEP_MAX);
            let alpha = alphas[index];
            ((1.0 - alpha) / alpha).sqrt()
        };
        let sigma_min = to_sigma(0.0);
        let sigma_max = to_sigma(TIMESTEP_MAX as f32);
        get_sigmas(self.schedule, self.steps, sigma_min, sigma_max, to_sigma)
            .map_err(|err: SigmaError| SamplerPlanError::InvalidAlphas(err.to_string()))
    }
}

/// Resolve already-resolved wire names to a dispatch plan.
///
/// `euler` is the canonical SD1.5 row name and stays on the landed DDIM path;
/// `ddim`/`ddim_trailing` name that path explicitly. `euler_a` and
/// `dpm++2m` use their landed host step functions over the requested sigma
/// grid. Fewer than two steps has no host grid, so it stays on the named DDIM
/// path; every other name is refused with the missing kernel named.
pub fn plan(sampler: &str, scheduler: &str, steps: u32) -> Result<SamplerPlan, SamplerPlanError> {
    let schedule = match scheduler {
        "discrete" => SigmaScheduleKind::Discrete,
        "karras" => SigmaScheduleKind::Karras,
        "exponential" => SigmaScheduleKind::Exponential,
        other => {
            return Err(SamplerPlanError::MissingKernel(format!(
                "scheduler '{other}' requires unlanded kernel '{other}'"
            )));
        }
    };
    let named_ddim = || SamplerPlan {
        kernel: SamplerKernel::Ddim,
        schedule: SigmaScheduleKind::Discrete,
        steps,
    };
    match sampler {
        "euler" | "ddim" | "ddim_trailing" if schedule == SigmaScheduleKind::Discrete => {
            Ok(named_ddim())
        }
        "euler_a" if steps >= 2 => Ok(SamplerPlan {
            kernel: SamplerKernel::EulerA,
            schedule,
            steps,
        }),
        "dpm++2m" if steps >= 2 => Ok(SamplerPlan {
            kernel: SamplerKernel::Dpmpp2m,
            schedule,
            steps,
        }),
        "euler_a" | "dpm++2m" => Ok(named_ddim()),
        other => Err(SamplerPlanError::MissingKernel(format!(
            "sampler '{other}' with scheduler '{scheduler}' requires unlanded kernel '{other}'"
        ))),
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp, clippy::cast_precision_loss)]
#[path = "sampler_plan/tests.rs"]
mod tests;
