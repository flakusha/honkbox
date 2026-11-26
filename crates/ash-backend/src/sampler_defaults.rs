//! Canonical SD1.5 recipe row plus request → dispatch validation.
//!
//! The row lives in `honkbox_sd_core`, so the server's curated recipes and
//! this backend read the same literal. Landed kernels are DDIM/discrete plus
//! host Euler-a and DPM++ 2M over sigma grids; a name without a callable
//! kernel is refused here, never replaced by the default.

use crate::{checkpoint_family::CheckpointFamily, sampler_plan::SamplerPlan};
use honkbox_sd_core::{SD15_RECIPE, Sampler, Scheduler, SdError, Txt2ImgRequest};

/// Default row for a checkpoint family, when one has landed.
#[must_use]
pub(crate) fn default_for(family: CheckpointFamily) -> Option<&'static honkbox_sd_core::Recipe> {
    match family {
        CheckpointFamily::Sd15 => Some(&SD15_RECIPE),
        CheckpointFamily::Sd2 | CheckpointFamily::Sdxl | CheckpointFamily::Unknown => None,
    }
}

/// Resolve the request against the shared SD1.5 row and the kernel plan.
///
/// Absent overrides resolve to the row; a named override is admitted only
/// when its kernel actually exists. Anything else is refused with the
/// missing kernel named, never silently replaced by the default.
pub(crate) fn plan_for(req: &Txt2ImgRequest) -> Result<SamplerPlan, SdError> {
    let Some(defaults) = default_for(CheckpointFamily::Sd15) else {
        return Err(SdError::Backend(
            "ash-sd: no sampler default row for this family".to_owned(),
        ));
    };
    let sampler = req.sampler.map_or(defaults.sampler.name(), Sampler::name);
    let scheduler = req
        .scheduler
        .map_or(defaults.scheduler.name(), Scheduler::name);
    crate::sampler_plan::plan(sampler, scheduler, req.steps)
        .map_err(|err| SdError::Backend(format!("ash-sd: {err}")))
}

/// Host-side admission check; `generate` keeps the plan for dispatch.
#[cfg(test)]
pub(crate) fn validate(req: &Txt2ImgRequest) -> Result<(), SdError> {
    plan_for(req).map(|_| ())
}

#[cfg(test)]
#[path = "sampler_defaults/tests.rs"]
mod tests;
