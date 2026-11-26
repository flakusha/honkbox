//! Eta=0 DDIM loop over caller-supplied latents, schedule and predictions.
//!
//! The diffusion backbone is not implemented here: `predict` receives the
//! current latent and step index and returns its noise prediction. Callers can
//! capture a conditioned embedding in that closure once the `UNet` lands.

use crate::{
    VkError,
    device::VulkanDevice,
    sampler::{DdimAlphas, DdimStep},
};
use std::sync::Arc;

/// Reusable single-step kernel plus the schedule loop around it.
pub struct DdimSampler {
    step: DdimStep,
}

impl DdimSampler {
    /// One pipeline: the DDIM eta=0 update.
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self, VkError> {
        Ok(Self {
            step: DdimStep::new(device)?,
        })
    }

    /// Walk `cumprod` from `t` to `t-1`, calling `predict` once per step.
    ///
    /// `cumprod` holds `steps + 1` values in (0, 1], strictly increasing from
    /// the noisiest timestep to the cleanest (real SD `alphas_cumprod` decrease
    /// with t); the initial latent is supplied by the caller. The closure
    /// receives that latent and the zero-based step index.
    pub fn run<F>(
        &self,
        initial_latent: &[f32],
        cumprod: &[f32],
        mut predict: F,
    ) -> Result<Vec<f32>, VkError>
    where
        F: FnMut(&[f32], usize) -> Result<Vec<f32>, VkError>,
    {
        if cumprod.len() < 2 || initial_latent.is_empty() {
            return Err(VkError::Device(
                "ddim sampler: need at least two alphas and a non-empty latent".into(),
            ));
        }
        let mut latent = initial_latent.to_vec();
        for index in 0..cumprod.len() - 1 {
            let out_of_range =
                || VkError::Device("ddim sampler: schedule index out of range".into());
            let alpha = cumprod.get(index).copied().ok_or_else(out_of_range)?;
            let alpha_prev = cumprod.get(index + 1).copied().ok_or_else(out_of_range)?;
            if alpha_prev <= alpha {
                return Err(VkError::Device(
                    "ddim sampler: cumulative alphas must increase while denoising".into(),
                ));
            }
            let alphas = DdimAlphas::from_cumprod(alpha, alpha_prev)?;
            let prediction = predict(&latent, index)?;
            latent = self.step.run(&latent, &prediction, alphas)?;
        }
        Ok(latent)
    }
}

#[cfg(test)]
#[path = "ddim_sampler/tests.rs"]
mod tests;
