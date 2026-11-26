//! Flow-sigma conditioning: Fourier embedding, shifted schedule, Euler step.
//!
//! ponytail: host-side f32 math; promote to kernels only if profiling shows it
//! dominates a step.

#![allow(clippy::cast_precision_loss)]

use crate::VkError;

use super::invalid;

/// Even-width half-cos/half-sin embedding of a sigma in `[0, 1]`.
pub fn sigma_embedding(sigma: f32, width: usize, theta: f32) -> Result<Vec<f32>, VkError> {
    if !sigma.is_finite() || !(0.0..=1.0).contains(&sigma) {
        return Err(invalid("sigma", "must be finite in [0, 1]"));
    }
    if width == 0 || !width.is_multiple_of(2) {
        return Err(invalid("width", "must be even and non-zero"));
    }
    if !theta.is_finite() || theta <= 0.0 {
        return Err(invalid("theta", "must be finite and positive"));
    }

    let half = width / 2;
    let mut out = Vec::with_capacity(width);
    for i in 0..half {
        let angle = sigma * theta.powf(-2.0 * i as f32 / half as f32);
        out.push(angle.cos());
    }
    for i in 0..half {
        let angle = sigma * theta.powf(-2.0 * i as f32 / half as f32);
        out.push(angle.sin());
    }
    if out.iter().any(|value| !value.is_finite()) {
        return Err(invalid("embedding", "must be finite"));
    }
    Ok(out)
}

/// Descending sigma grid with `t / (t + shift * (1 - t))`, ending at zero.
pub fn shifted_schedule(steps: usize, shift: f32) -> Result<Vec<f32>, VkError> {
    if steps < 2 {
        return Err(invalid("steps", "must be at least 2"));
    }
    if !shift.is_finite() || shift <= 0.0 {
        return Err(invalid("shift", "must be finite and positive"));
    }
    if steps.checked_mul(std::mem::size_of::<f32>()).is_none() {
        return Err(invalid("steps", "allocation overflow"));
    }

    let denominator = (steps - 1) as f32;
    let mut out = Vec::with_capacity(steps);
    let mut previous = f32::INFINITY;
    for index in 0..steps {
        let t = 1.0 - index as f32 / denominator;
        let sigma = t / (t + shift * (1.0 - t));
        if !sigma.is_finite() || sigma > previous {
            return Err(invalid("sigma", "must be finite and descending"));
        }
        previous = sigma;
        out.push(sigma);
    }
    Ok(out)
}

/// Explicit Euler update with a descending flow sigma.
pub fn euler_step(
    latent: &[f32],
    velocity: &[f32],
    sigma: f32,
    sigma_next: f32,
) -> Result<Vec<f32>, VkError> {
    if latent.is_empty() {
        return Err(invalid("latent", "must be non-empty"));
    }
    if latent.len() != velocity.len() {
        return Err(invalid("velocity", "length must match latent"));
    }
    if let Some(index) = latent.iter().position(|value| !value.is_finite()) {
        return Err(invalid(
            "latent",
            &format!("element {index} must be finite"),
        ));
    }
    if let Some(index) = velocity.iter().position(|value| !value.is_finite()) {
        return Err(invalid(
            "velocity",
            &format!("element {index} must be finite"),
        ));
    }
    if !sigma.is_finite() {
        return Err(invalid("sigma", "must be finite"));
    }
    if !sigma_next.is_finite() {
        return Err(invalid("sigma_next", "must be finite"));
    }

    let delta = sigma_next - sigma;
    let mut out = Vec::with_capacity(latent.len());
    for (value, speed) in latent.iter().zip(velocity) {
        out.push(value + delta * speed);
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::float_cmp)] // schedule tests assert exact endpoint constants
#[path = "flow/tests.rs"]
mod tests;
