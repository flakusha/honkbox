//! Sampling primitives for the direct-Vulkan path: seeded latent noise and
//! the DDIM (eta=0) denoising step.
//!
//! Nothing here starts a generation: the scheduler needs a model prediction,
//! and `generate` still names the missing pieces instead of faking an image.

use crate::{
    VkError,
    compute::{DDIM_STEP_SPIRV, GpuBuffer, Kernel, f32_bytes, f32_from_bytes, spirv_words},
    device::{CapacityRequirements, VulkanDevice},
};
#[cfg(feature = "ash-sd")]
use honkbox_sd_core::splitmix64;
use std::sync::Arc;

const LOCAL_SIZE: usize = 64;

/// Square-root coefficients of consecutive cumulative alphas.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DdimAlphas {
    /// `sqrt(alpha_t)`.
    pub sqrt_alpha: f32,
    /// `sqrt(1 - alpha_t)`.
    pub sqrt_one_minus_alpha: f32,
    /// `sqrt(alpha_{t-1})`.
    pub sqrt_alpha_prev: f32,
    /// `sqrt(1 - alpha_{t-1})`.
    pub sqrt_one_minus_alpha_prev: f32,
}

impl DdimAlphas {
    /// Derive the coefficients from two cumulative alphas (current, previous).
    pub fn from_cumprod(alpha: f32, alpha_prev: f32) -> Result<Self, VkError> {
        let valid = |v: f32| v.is_finite() && v > 0.0 && v <= 1.0;
        if !valid(alpha) || !valid(alpha_prev) {
            return Err(VkError::Device(
                "ddim: cumulative alphas must be finite and in (0, 1]".into(),
            ));
        }
        Ok(Self {
            sqrt_alpha: alpha.sqrt(),
            sqrt_one_minus_alpha: (1.0 - alpha).sqrt(),
            sqrt_alpha_prev: alpha_prev.sqrt(),
            sqrt_one_minus_alpha_prev: (1.0 - alpha_prev).sqrt(),
        })
    }
}

/// Reusable pipeline for one DDIM eta=0 update over a latent tensor.
pub struct DdimStep {
    kernel: Kernel,
}

impl DdimStep {
    /// Compile-time-embedded SPIR-V → shader module, layout and pipeline.
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self, VkError> {
        Ok(Self {
            kernel: Kernel::new(device, &spirv_words(DDIM_STEP_SPIRV))?,
        })
    }

    /// `x_{t-1} = sqrt(a_prev) * (x_t - sqrt(1-a_t) * eps) / sqrt(a_t)
    ///           + sqrt(1-a_prev) * eps`
    pub fn run(
        &self,
        latent: &[f32],
        prediction: &[f32],
        alphas: DdimAlphas,
    ) -> Result<Vec<f32>, VkError> {
        let invalid = || {
            VkError::Device("ddim: non-empty latent and prediction of equal length required".into())
        };
        if latent.is_empty() || latent.len() != prediction.len() {
            return Err(invalid());
        }
        let length = u32::try_from(latent.len()).map_err(|_| invalid())?;
        let bytes = latent
            .len()
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| VkError::Device("ddim: byte length overflow".into()))?;
        let bytes_u64 =
            u64::try_from(bytes).map_err(|_| VkError::Device("ddim: buffer too large".into()))?;
        let workgroups = u32::try_from(latent.len().div_ceil(LOCAL_SIZE))
            .map_err(|_| VkError::Device("ddim: too many elements".into()))?;

        self.kernel.device.info.admit(&CapacityRequirements {
            workgroup_count: [workgroups, 1, 1],
            storage_range: bytes_u64,
            ..CapacityRequirements::default()
        })?;

        let params = [
            length,
            alphas.sqrt_alpha.to_bits(),
            alphas.sqrt_one_minus_alpha.to_bits(),
            alphas.sqrt_alpha_prev.to_bits(),
            alphas.sqrt_one_minus_alpha_prev.to_bits(),
        ]
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect::<Vec<u8>>();
        let latent_buf = GpuBuffer::new(&self.kernel.device, &f32_bytes(latent))?;
        let prediction_buf = GpuBuffer::new(&self.kernel.device, &f32_bytes(prediction))?;
        let output = GpuBuffer::new(&self.kernel.device, &vec![0u8; bytes])?;
        let params_buf = GpuBuffer::new(&self.kernel.device, &params)?;
        let result = self.kernel.dispatch(
            &[latent_buf, prediction_buf, output, params_buf],
            [bytes_u64, bytes_u64, bytes_u64, 20],
            2,
            bytes,
            [workgroups, 1, 1],
        )?;
        Ok(f32_from_bytes(&result))
    }
}

/// One Euler-a (ancestral) denoising step, computed on the host in f32.
///
/// Mirrors the sigma-space update in stable-diffusion.cpp `sample_euler_ancestral`
/// (MIT, leejet 2023); the equations are reimplemented here, no upstream source
/// text is copied. `denoised` is the model output at `sigma`; caller-supplied
/// `noise` is used only when `eta > 0`, so this stays device-independent.
///
/// Provenance: MIT upstream step-update equation, white-room reimplementation.
#[allow(clippy::float_cmp)] // sigma grid endpoints are exact zero
pub fn euler_a_step(
    latent: &[f32],
    denoised: &[f32],
    sigma: f32,
    sigma_next: f32,
    eta: f32,
    noise: Option<&[f32]>,
) -> Result<Vec<f32>, VkError> {
    if latent.is_empty() || latent.len() != denoised.len() {
        return Err(VkError::Device(
            "euler-a: non-empty latent and denoised of equal length required".into(),
        ));
    }
    if !sigma.is_finite()
        || sigma <= 0.0
        || !sigma_next.is_finite()
        || sigma_next < 0.0
        || sigma_next > sigma
    {
        return Err(VkError::Device("euler-a: invalid sigma pair".into()));
    }
    if !eta.is_finite() || eta < 0.0 {
        return Err(VkError::Device(
            "euler-a: eta must be finite and non-negative".into(),
        ));
    }
    if sigma_next == 0.0 {
        return Ok(denoised.to_vec());
    }
    if eta == 0.0 {
        let ratio = sigma_next / sigma;
        return Ok(latent
            .iter()
            .zip(denoised)
            .map(|(x, d)| ratio * x + (1.0 - ratio) * d)
            .collect());
    }
    let noise =
        noise.ok_or_else(|| VkError::Device("euler-a: noise required when eta > 0".into()))?;
    if noise.len() != latent.len() {
        return Err(VkError::Device("euler-a: noise length mismatch".into()));
    }
    let from_sq = sigma * sigma;
    let to_sq = sigma_next * sigma_next;
    let term = to_sq * (from_sq - to_sq) / from_sq;
    let sigma_up = sigma_next.min(eta * term.max(0.0).sqrt());
    let down_sq = to_sq - sigma_up * sigma_up;
    let sigma_down = if down_sq > 0.0 { down_sq.sqrt() } else { 0.0 };
    let ratio = sigma_down / sigma;
    Ok(latent
        .iter()
        .zip(denoised)
        .zip(noise)
        .map(|((x, d), n)| ratio * x + (1.0 - ratio) * d + n * sigma_up)
        .collect())
}

/// One DPM++ 2M step, computed on the host in f32.
///
/// Mirrors `sample_dpmpp_2m` in stable-diffusion.cpp (MIT, leejet 2023).
/// Pass `old_denoised` and `sigma_prev` together after the first step;
/// omitting both selects the upstream first-step update. No kernel, model or
/// download is involved.
///
/// Provenance: MIT upstream step-update equation, white-room reimplementation.
#[allow(clippy::float_cmp)] // sigma grid endpoints are exact zero
pub fn dpmpp_2m_step(
    latent: &[f32],
    denoised: &[f32],
    old_denoised: Option<&[f32]>,
    sigma_prev: Option<f32>,
    sigma: f32,
    sigma_next: f32,
) -> Result<Vec<f32>, VkError> {
    if latent.is_empty() || latent.len() != denoised.len() {
        return Err(VkError::Device(
            "dpm++-2m: non-empty latent and denoised of equal length required".into(),
        ));
    }
    if old_denoised.is_some() != sigma_prev.is_some() {
        return Err(VkError::Device(
            "dpm++-2m: old_denoised and sigma_prev must be supplied together".into(),
        ));
    }
    if let Some(old) = old_denoised
        && old.len() != latent.len()
    {
        return Err(VkError::Device(
            "dpm++-2m: old denoised length mismatch".into(),
        ));
    }
    if !sigma.is_finite()
        || sigma <= 0.0
        || !sigma_next.is_finite()
        || sigma_next < 0.0
        || sigma_next > sigma
    {
        return Err(VkError::Device("dpm++-2m: invalid sigma pair".into()));
    }
    if let Some(prev) = sigma_prev
        && (!prev.is_finite() || prev < sigma)
    {
        return Err(VkError::Device(
            "dpm++-2m: sigma_prev must be >= sigma".into(),
        ));
    }
    if sigma_next == 0.0 {
        return Ok(denoised.to_vec());
    }
    let h = (sigma / sigma_next).ln();
    let a = sigma_next / sigma;
    let b = (-h).exp() - 1.0;
    let (Some(old), Some(prev)) = (old_denoised, sigma_prev) else {
        return Ok(latent
            .iter()
            .zip(denoised)
            .map(|(x, d)| a * x - b * d)
            .collect());
    };
    let h_last = (prev / sigma).ln();
    let r = h_last / h;
    if !r.is_finite() || r <= 0.0 {
        return Err(VkError::Device("dpm++-2m: degenerate step ratio".into()));
    }
    let weight = 1.0 / (2.0 * r);
    Ok(latent
        .iter()
        .zip(denoised)
        .zip(old)
        .map(|((x, d), o)| a * x - b * ((1.0 + weight) * d - weight * o))
        .collect())
}

/// Deterministic Gaussian `N(0, 1)` latent noise, derived only from a seed
/// and an index.
///
/// Box-Muller transform over `splitmix64` hashes: two hashes per pair give two
/// uniforms in `(0, 1)`, which map to two independent standard normals.
#[cfg(feature = "ash-sd")]
#[allow(clippy::cast_precision_loss)] // u32 -> f64 is exact; hash bits only
#[allow(clippy::cast_possible_truncation)] // f32 is the pipeline tensor format
pub fn seeded_gaussian_noise(len: usize, seed: u64) -> Result<Vec<f32>, VkError> {
    let mut noise = Vec::with_capacity(len);
    let mut pair = 0u64;
    while noise.len() < len {
        let u1 = uniform01(splitmix64(seed ^ pair.wrapping_mul(2)));
        let u2 = uniform01(splitmix64(seed ^ pair.wrapping_mul(2).wrapping_add(1)));
        let radius = (-2.0 * u1.ln()).sqrt();
        let angle = std::f64::consts::TAU * u2;
        noise.push((radius * angle.cos()) as f32);
        if noise.len() < len {
            noise.push((radius * angle.sin()) as f32);
        }
        pair += 1;
    }
    if noise.iter().any(|v| !v.is_finite()) {
        return Err(VkError::Device("latent noise: non-finite sample".into()));
    }
    Ok(noise)
}

/// Uniform in `(0, 1)` from a 64-bit hash: 32 random bits plus a half-unit
/// offset, so `ln` never sees zero.
#[cfg(feature = "ash-sd")]
#[allow(clippy::cast_precision_loss)] // u32 -> f64 is exact
fn uniform01(hash: u64) -> f64 {
    const INV_2_POW_32: f64 = 1.0 / 4_294_967_296.0;
    let bits = u32::try_from(hash >> 32).expect("shifted hash fits u32");
    (f64::from(bits) + 0.5) * INV_2_POW_32
}

/// Alias for the pre-Gaussian name, kept for the existing `sd.rs` call site.
///
/// ponytail: delete once `sd.rs` calls `seeded_gaussian_noise` directly.
#[cfg(feature = "ash-sd")]
pub fn seeded_uniform_noise(len: usize, seed: u64) -> Result<Vec<f32>, VkError> {
    seeded_gaussian_noise(len, seed)
}

#[cfg(test)]
#[allow(clippy::excessive_precision)] // golden vectors are transcribed at reference precision
#[path = "sampler/tests.rs"]
mod tests;
