//! eight-step CFG-0 Krea 2 Turbo schedule over the shared flow substrate.
//!
//! Only the token-dependent shift is Krea-specific. The sigma grid and
//! explicit Euler update come from [`crate::dit::flow`]; there is no CFG
//! branch, negative branch, `LoRA` path, or second scheduler.

// ponytail: synthetic fixture truncates a recorded token bound.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use crate::VkError;
use crate::dit::flow::{euler_step, shifted_schedule};

const STEPS: usize = 8;
const LOW_TOKENS: f32 = 256.0;
const HIGH_TOKENS: f32 = 6400.0;
const SHIFT_LOW: f32 = 0.5;

fn invalid(field: &str, detail: &str) -> VkError {
    VkError::Device(format!("krea2 turbo: {field} {detail}"))
}

/// Recorded Turbo recipe. `mu` is the shift at the high token bound; the
/// low bound uses `0.5`. Both bounds come from the research candidate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TurboConfig {
    /// Eight sigma samples.
    pub steps: usize,
    /// Turbo is CFG-0; any other value is refused.
    pub cfg: f32,
    /// High-token shift (`mu` in the reference).
    pub mu: f32,
    /// Token count used to interpolate the shift.
    pub tokens: usize,
}

impl Default for TurboConfig {
    fn default() -> Self {
        Self {
            steps: STEPS,
            cfg: 0.0,
            mu: 1.15,
            tokens: LOW_TOKENS as usize,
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
        if !self.mu.is_finite() || self.mu < SHIFT_LOW {
            return Err(invalid("mu", "must be finite and at least 0.5"));
        }
        if self.tokens == 0 {
            return Err(invalid("tokens", "must be non-zero"));
        }
        Ok(())
    }
}

/// Linear interpolation `0.5 .. mu` over `256 .. 6400` tokens, clamped at
/// both ends. ponytail: linear rule from the research note; replace with the
/// pinned reference curve when exact tensor-level parity is required.
pub fn token_shift(tokens: usize, mu: f32) -> Result<f32, VkError> {
    if tokens == 0 {
        return Err(invalid("tokens", "must be non-zero"));
    }
    if !mu.is_finite() || mu < SHIFT_LOW {
        return Err(invalid("mu", "must be finite and at least 0.5"));
    }
    let count = (tokens as f32).clamp(LOW_TOKENS, HIGH_TOKENS);
    let fraction = (count - LOW_TOKENS) / (HIGH_TOKENS - LOW_TOKENS);
    let shift = SHIFT_LOW + (mu - SHIFT_LOW) * fraction;
    if !shift.is_finite() || shift <= 0.0 {
        return Err(invalid("shift", "must be finite and positive"));
    }
    Ok(shift)
}

/// Descending eight-step sigma grid with the token-dependent shift.
pub fn turbo_sigmas(config: &TurboConfig) -> Result<Vec<f32>, VkError> {
    config.validate()?;
    shifted_schedule(config.steps, token_shift(config.tokens, config.mu)?)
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
