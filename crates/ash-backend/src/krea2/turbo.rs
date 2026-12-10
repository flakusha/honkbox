//! Eight-step CFG-0 Krea 2 Turbo schedule over the shared flow substrate.
//!
//! Pinned recipe: diffusers v0.39.0 `Krea2Pipeline.__call__` with the
//! distilled checkpoint (`is_distilled`) takes `linspace(1, 1/8, 8)` as flow
//! times, the fixed `mu = 1.15` and the scheduler's default exponential
//! dynamic shift `exp(mu) / (exp(mu) + (1 / t - 1))`; the terminal sigma zero
//! is appended, so one loop makes eight Euler updates. Each update is the
//! shared [`crate::dit::flow::euler_step`]; there is no CFG branch, negative
//! branch, `LoRA` path or second scheduler. The base checkpoint's 28-step /
//! CFG 4.5 recipe with a resolution-dependent `mu` is Raw and is refused by
//! name.

// The step index is one of eight exact binary fractions.
#![allow(clippy::cast_precision_loss)]

use crate::VkError;
use crate::dit::flow::euler_step;

const STEPS: usize = 8;

/// Fixed shift parameter of the distilled Turbo checkpoint.
pub const DISTILLED_MU: f32 = 1.15;

fn invalid(field: &str, detail: &str) -> VkError {
    VkError::Device(format!("krea2 turbo: {field} {detail}"))
}

/// Recorded Turbo recipe.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TurboConfig {
    /// Eight sigma samples before the terminal zero.
    pub steps: usize,
    /// Turbo is CFG-0; any other value is refused.
    pub cfg: f32,
}

impl Default for TurboConfig {
    fn default() -> Self {
        Self {
            steps: STEPS,
            cfg: 0.0,
        }
    }
}

impl TurboConfig {
    /// Reject unusable recipes before any schedule or prediction.
    pub fn validate(&self) -> Result<(), VkError> {
        if self.steps != STEPS {
            return Err(invalid("steps", "Turbo requires 8"));
        }
        if self.cfg != 0.0 {
            return Err(invalid("cfg", "Turbo requires CFG 0"));
        }
        Ok(())
    }
}

/// Exponential dynamic shift of a flow time `t` in `(0, 1]` at the distilled
/// `mu`: `exp(mu) / (exp(mu) + (1 / t - 1))`.
#[allow(clippy::cast_possible_truncation)] // f32 sigma grid, checked against f64 pins
fn time_shift(t: f32) -> f32 {
    // f64 intermediate: the terminal `t == 1` sample must land on exactly 1.0
    // in f32, which `(weight + 1.0) - 1.0` rounding in f32 would miss.
    let weight = f64::from(DISTILLED_MU).exp();
    let time = f64::from(t);
    (weight / (weight + (1.0 / time - 1.0))) as f32
}

/// Descending Turbo sigma grid: eight samples plus the terminal zero.
pub fn turbo_sigmas(config: &TurboConfig) -> Result<Vec<f32>, VkError> {
    config.validate()?;
    let mut sigmas = Vec::with_capacity(STEPS + 1);
    for index in 0..STEPS {
        sigmas.push(time_shift(1.0 - index as f32 / STEPS as f32));
    }
    sigmas.push(0.0);
    Ok(sigmas)
}

/// One CFG-0 denoise loop: a single prediction and Euler update per interval.
pub fn denoise(
    latent: &[f32],
    config: &TurboConfig,
    mut predict: impl FnMut(&[f32], f32) -> Result<Vec<f32>, VkError>,
) -> Result<Vec<f32>, VkError> {
    config.validate()?;
    if latent.is_empty() {
        return Err(invalid("latent", "must be non-empty"));
    }
    let sigmas = turbo_sigmas(config)?;
    let mut current = latent.to_vec();
    for pair in sigmas.windows(2) {
        let velocity = predict(&current, pair[0])?;
        current = euler_step(&current, &velocity, pair[0], pair[1])?;
    }
    Ok(current)
}

#[cfg(test)]
#[path = "turbo/tests.rs"]
mod tests;
