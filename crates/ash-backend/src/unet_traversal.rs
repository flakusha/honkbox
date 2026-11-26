//! One-level `UNet` traversal: downsample → predict → upsample with skip → VAE.
//!
//! ponytail: a single down/up level and one VAE decoder block. Multi-scale
//! skips, stacked VAE blocks and checkpoint parity need real checkpoint specs.

use crate::{
    VkError,
    checkpoint::CheckpointMap,
    conv_transpose::ConvTransposeShape,
    conv2d::ConvShape,
    ddim_sampler::DdimSampler,
    device::VulkanDevice,
    unet_downsample::{UnetDownsample, UnetDownsampleKeys, UnetDownsampleShape},
    unet_predict::{UnetPredictConfig, UnetPredictor},
    unet_stack::UnetStackError,
    unet_upsample::{UnetUpsample, UnetUpsampleKeys, UnetUpsampleShape},
    vae_decode::{VaeDecode, VaeWeights},
};
use std::path::Path;
use std::sync::Arc;

/// All caller-supplied weights and geometry for one traversal.
pub struct UnetTraversalConfig<'a> {
    /// Encoder downsample block.
    pub down_keys: UnetDownsampleKeys<'a>,
    /// Encoder geometry; output must match the predictor latent.
    pub down_shape: UnetDownsampleShape,
    /// Bottleneck predictor configuration.
    pub predict: UnetPredictConfig<'a>,
    /// Decoder upsample block; skip is the encoder output.
    pub up_keys: UnetUpsampleKeys<'a>,
    /// Decoder geometry; output must match the VAE input.
    pub up_shape: UnetUpsampleShape,
    /// VAE transposed-convolution geometry.
    pub vae_up_shape: ConvTransposeShape,
    /// VAE projection geometry.
    pub vae_proj_shape: ConvShape,
    /// VAE group count.
    pub vae_groups: usize,
    /// VAE block weights.
    pub vae_weights: VaeWeights<'a>,
    /// Shared group-norm epsilon.
    pub eps: f32,
}

fn axes(actual: [usize; 3], expected: [usize; 3], label: &str) -> Result<(), UnetStackError> {
    if actual == expected {
        Ok(())
    } else {
        Err(UnetStackError::Shape(format!(
            "{label}: got {actual:?}, expected {expected:?}"
        )))
    }
}

/// Schedule, timestep mapping and text tokens for one sampling walk.
pub struct SampleConfig<'a> {
    /// One timestep index per interval in `cumprod`.
    pub timesteps: &'a [usize],
    /// `[context_rows, channels]` token matrix.
    pub context: &'a [f32],
    /// Cumulative alphas, non-increasing, with `steps + 1` entries.
    pub cumprod: &'a [f32],
}

fn validate(config: &UnetTraversalConfig<'_>) -> Result<(), UnetStackError> {
    let (down_h, down_w) = config.down_shape.output()?;
    let attention = config.predict.attention_shape;
    let first = config
        .predict
        .blocks
        .first()
        .ok_or_else(|| UnetStackError::Shape("traversal: no bottleneck blocks".into()))?;
    axes(
        [
            config.down_shape.batch,
            config.down_shape.out_c,
            down_h * down_w,
        ],
        [
            attention.batch,
            attention.channels,
            attention.height * attention.width,
        ],
        "traversal: encoder output vs bottleneck",
    )?;
    if first.shape.in_c != attention.channels {
        return Err(UnetStackError::Shape(
            "traversal: bottleneck block channels mismatch".into(),
        ));
    }
    let (up_h, up_w) = config.up_shape.output()?;
    axes(
        [config.up_shape.batch, config.up_shape.out_c, up_h * up_w],
        [
            config.down_shape.batch,
            config.down_shape.in_c,
            config.down_shape.in_h * config.down_shape.in_w,
        ],
        "traversal: decoder output vs skip",
    )?;
    if config.up_shape.in_c != attention.channels {
        return Err(UnetStackError::Shape(
            "traversal: decoder input channels mismatch".into(),
        ));
    }
    axes(
        [
            config.vae_up_shape.batch,
            config.vae_up_shape.in_c,
            config.vae_up_shape.in_h * config.vae_up_shape.in_w,
        ],
        [config.up_shape.batch, config.up_shape.out_c, up_h * up_w],
        "traversal: VAE input vs decoder output",
    )?;
    axes(
        [
            config.vae_proj_shape.batch,
            config.vae_proj_shape.in_c,
            config.vae_proj_shape.in_h * config.vae_proj_shape.in_w,
        ],
        [
            config.vae_up_shape.batch,
            config.vae_up_shape.out_c,
            config.vae_up_shape.out_h * config.vae_up_shape.out_w,
        ],
        "traversal: VAE projection vs upsample",
    )
}

/// Composed one-level `UNet` traversal over one checkpoint.
pub struct UnetTraversal {
    device: Arc<VulkanDevice>,
    down: UnetDownsample,
    predict: UnetPredictor,
    up: UnetUpsample,
    vae: VaeDecode,
}

impl UnetTraversal {
    /// Instantiate every stage on the selected device.
    pub fn new(device: &Arc<VulkanDevice>, blocks: usize) -> Result<Self, VkError> {
        Ok(Self {
            device: Arc::clone(device),
            down: UnetDownsample::new(Arc::clone(device))?,
            predict: UnetPredictor::new(device, blocks)?,
            up: UnetUpsample::new(Arc::clone(device))?,
            vae: VaeDecode::new(Arc::clone(device))?,
        })
    }

    /// Run latent through the encoder, bottleneck, decoder and VAE block.
    pub fn run(
        &self,
        latent: &[f32],
        timestep: usize,
        conditioning: &[f32],
        map: &CheckpointMap,
        path: &Path,
        config: &UnetTraversalConfig<'_>,
    ) -> Result<Vec<f32>, UnetStackError> {
        validate(config)?;

        let downsampled = self
            .down
            .run(latent, map, path, &config.down_keys, config.down_shape)?;
        let predicted = self.predict.predict(
            &downsampled,
            timestep,
            conditioning,
            map,
            path,
            &config.predict,
        )?;
        let upsampled = self.up.run(
            &predicted,
            latent,
            map,
            path,
            &config.up_keys,
            config.up_shape,
        )?;
        Ok(self.vae.run(
            &upsampled,
            config.vae_up_shape,
            config.vae_groups,
            config.eps,
            config.vae_proj_shape,
            &config.vae_weights,
        )?)
    }

    /// Walk an eta=0 DDIM schedule, predicting through the same traversal.
    ///
    /// `timesteps` has one entry per interval in `cumprod`; decoding happens
    /// once after the last step. The closure reuses down/predict/up so the
    /// diffusion state keeps the latent's full spatial shape.
    pub fn sample(
        &self,
        initial: &[f32],
        schedule: &SampleConfig<'_>,
        map: &CheckpointMap,
        path: &Path,
        config: &UnetTraversalConfig<'_>,
    ) -> Result<Vec<f32>, UnetStackError> {
        validate(config)?;
        if schedule.timesteps.len() + 1 != schedule.cumprod.len() {
            return Err(UnetStackError::Shape(
                "sample: need one timestep per schedule interval".into(),
            ));
        }
        let sampler = DdimSampler::new(Arc::clone(&self.device))?;
        let latent = sampler.run(initial, schedule.cumprod, |current, index| {
            let timestep = schedule.timesteps[index];
            let downsampled =
                self.down
                    .run(current, map, path, &config.down_keys, config.down_shape)?;
            let predicted = self.predict.predict(
                &downsampled,
                timestep,
                schedule.context,
                map,
                path,
                &config.predict,
            )?;
            Ok(self.up.run(
                &predicted,
                current,
                map,
                path,
                &config.up_keys,
                config.up_shape,
            )?)
        })?;
        Ok(self.vae.run(
            &latent,
            config.vae_up_shape,
            config.vae_groups,
            config.eps,
            config.vae_proj_shape,
            &config.vae_weights,
        )?)
    }
}

#[cfg(test)]
#[path = "unet_traversal/tests.rs"]
mod tests;
