//! Host-side sigma grids for sampler dispatch (`TASK-ash-sampler-dispatch`).
//!
//! Mirrors the vendored `denoiser.hpp` schedules on the CPU: discrete, Karras
//! (rho = 7, `sigma_min` clamped to 1e-6), and exponential (log-spaced). Each
//! returns `steps` sigmas plus a terminal 0 for host step functions such as
//! `euler_a_step`/`dpmpp_2m_step`; `DdimSampler::run` instead consumes
//! cumulative alphas. No GPU work and no checkpoint data are involved.
//!
//! Grids need at least two steps; upstream `denoiser.hpp` handles n=0/n=1
//! separately and dispatch keeps those cases on the DDIM path. No parity with
//! those degenerate upstream schedules is claimed here.

use std::fmt;

/// The three schedules the Ash path can produce on the host today.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SigmaScheduleKind {
    /// Vendored discrete grid: timesteps 999 → 0 mapped through `t_to_sigma`.
    Discrete,
    /// Karras et al. (2022) rho=7 spacing, with `sigma_min` floored at 1e-6.
    Karras,
    /// Evenly spaced in log-sigma from `sigma_max` down to `sigma_min`.
    Exponential,
}

/// Inputs that cannot produce a usable grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SigmaError {
    /// Fewer than two steps: the log/Karras spacing divides by `n - 1`.
    InvalidStepCount,
    /// Non-finite, non-positive, or inverted sigma bounds.
    InvalidRange,
}

impl fmt::Display for SigmaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidStepCount => write!(f, "sigma grid needs at least 2 steps"),
            Self::InvalidRange => write!(f, "sigma grid needs finite 0 < sigma_min < sigma_max"),
        }
    }
}

impl std::error::Error for SigmaError {}

/// Build the sigma grid, including the terminal zero.
// ponytail: host grids are small (<= a few hundred steps); f64 intermediates
// keep the upstream equations, with explicit casts after each step.
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub fn get_sigmas(
    kind: SigmaScheduleKind,
    steps: u32,
    sigma_min: f32,
    sigma_max: f32,
    t_to_sigma: impl Fn(f32) -> f32,
) -> Result<Vec<f32>, SigmaError> {
    if steps < 2 {
        return Err(SigmaError::InvalidStepCount);
    }
    if !sigma_min.is_finite()
        || !sigma_max.is_finite()
        || sigma_min <= 0.0
        || sigma_max <= sigma_min
    {
        return Err(SigmaError::InvalidRange);
    }
    let n = usize::try_from(steps).unwrap_or(usize::MAX);
    let mut sigmas = Vec::with_capacity(n + 1);
    match kind {
        SigmaScheduleKind::Discrete => {
            let t_max = 999.0_f64;
            let step = t_max / (n - 1) as f64;
            for i in 0..n {
                let t = (t_max - step * i as f64) as f32;
                sigmas.push(t_to_sigma(t));
            }
        }
        SigmaScheduleKind::Exponential => {
            let lo = f64::from(sigma_min).ln();
            let hi = f64::from(sigma_max).ln();
            let step = (hi - lo) / (n - 1) as f64;
            for i in 0..n {
                sigmas.push((hi - step * i as f64).exp() as f32);
            }
        }
        SigmaScheduleKind::Karras => {
            let rho = 7.0_f64;
            let lo = f64::from(sigma_min.max(1e-6)).powf(1.0 / rho);
            let hi = f64::from(sigma_max).powf(1.0 / rho);
            for i in 0..n {
                let t = i as f64 / (n - 1) as f64;
                sigmas.push((hi + t * (lo - hi)).powf(rho) as f32);
            }
        }
    }
    sigmas.push(0.0);
    Ok(sigmas)
}

#[cfg(test)]
#[allow(clippy::float_cmp, clippy::cast_precision_loss)] // schedule tests use exact endpoints and small loop indices
#[path = "sigma_schedule/tests.rs"]
mod tests;
