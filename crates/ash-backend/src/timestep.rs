//! Sinusoidal timestep embedding through two caller-weighted linear layers.
//!
//! ponytail: the frequency table is computed on the host (a few dozen f32
//! values) rather than by a shader; add a kernel only if profiling shows it
//! matters.

use crate::{VkError, device::VulkanDevice, matmul::MatMul, silu::Silu};
use std::sync::Arc;

/// Projection weights for the timestep MLP.
pub struct TimestepWeights<'a> {
    /// `[embedding_dim, hidden]` first linear layer.
    pub w1: &'a [f32],
    /// `[hidden, channels]` second linear layer.
    pub w2: &'a [f32],
}

/// Sinusoidal encoding → linear → `SiLU` → linear.
pub struct TimestepEmbed {
    first: MatMul,
    activation: Silu,
    second: MatMul,
}

fn word(value: usize) -> Result<f32, VkError> {
    let converted = u16::try_from(value)
        .map_err(|_| VkError::Device("timestep: value exceeds u16::MAX".into()))?;
    Ok(f32::from(converted))
}

/// Diffusers-style sinusoidal table: `cos(freq_0..freq_half)` followed by
/// `sin(freq_0..freq_half)`; odd widths end in one zero slot.
pub fn sinusoidal(timestep: usize, dim: usize, max_period: usize) -> Result<Vec<f32>, VkError> {
    if dim == 0 || max_period == 0 {
        return Err(VkError::Device(
            "timestep: embedding width and max period must be positive".into(),
        ));
    }
    let half = dim / 2;
    let half_width = word(half)?;
    let period = word(max_period)?;
    let step = word(timestep)?;
    let log_period = period.ln();
    let mut out = vec![0.0_f32; dim];
    for index in 0..half {
        let exponent = -2.0 * word(index)? * log_period / half_width;
        let angle = step * exponent.exp();
        out[index] = angle.cos();
        out[half + index] = angle.sin();
    }
    Ok(out)
}

impl TimestepEmbed {
    /// Two matmuls plus the shared `SiLU` kernel.
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self, VkError> {
        Ok(Self {
            first: MatMul::new(Arc::clone(&device))?,
            activation: Silu::new(Arc::clone(&device))?,
            second: MatMul::new(device)?,
        })
    }

    /// Return the `channels`-wide embedding for one diffusion timestep.
    pub fn run(
        &self,
        timestep: usize,
        weights: &TimestepWeights<'_>,
        embedding_dim: usize,
        hidden: usize,
        channels: usize,
    ) -> Result<Vec<f32>, VkError> {
        let embedding = sinusoidal(timestep, embedding_dim, 10_000)?;
        let projected = self
            .first
            .run(&embedding, weights.w1, 1, embedding_dim, hidden)?;
        let activated = self.activation.run(&projected)?;
        self.second.run(&activated, weights.w2, 1, hidden, channels)
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp)] // embedding test asserts exact zero padding
#[path = "timestep/tests.rs"]
mod tests;
