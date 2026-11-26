// size-allow: 480
//! `SdPipeline` adapter for the caller-weighted MOSS path.
//!
//! Nothing is loaded, downloaded or synthesized here: manifest geometry, Qwen
//! weights, the text projection, the `DiT` stack and the VAE adapter weights all
//! come from the constructor. `generate` renders prompt and negative prompt
//! through the shared Qwen prefill, projects the hidden rows into the flow
//! width, runs the recorded shifted-flow loop and decodes through the pinned
//! FLUX.2-small adapter. No sampler, vision tower or second runtime is added.

use crate::VkError;

use crate::llm::qwen35::{Qwen35DenseWeights, Qwen35Geometry};
use crate::moss_conditioning::{MossConditioningSpec, condition_with_qwen_prefill};
use crate::moss_flow::{MossFlowConfig, run_projected_stacked_flow};
use crate::moss_image::{MossStackWeights, MossTinyConfig, negative_skip_layers_for_depth};
use crate::moss_manifest::MossManifest;
use crate::moss_vae::{decode_synthetic, geometry as vae_geometry};
use crate::sampler::seeded_uniform_noise;
use crate::sd::{reject_unsupported_conditioning, rgba};
use crate::tokenizer::Tokenizer;
use crate::vae_family_adapters::OwnedAdapterWeights;
use honkbox_sd_core::{GeneratedImage, MAX_EDGE, SdError, SdPipeline, Txt2ImgRequest};
use std::sync::atomic::{AtomicBool, Ordering};

/// Backend tag recorded in bundle sidecars for this path.
pub const MOSS_ASH_BACKEND_ID: &str = "ash-moss";

fn backend(message: impl std::fmt::Display) -> SdError {
    SdError::Backend(message.to_string())
}

/// Deterministic MOSS image pipeline over caller-supplied weights.
pub struct MossSdPipeline {
    conditioning: MossConditioningSpec,
    config: MossTinyConfig,
    flow: MossFlowConfig,
    qwen_geometry: Qwen35Geometry,
    qwen_weights: Qwen35DenseWeights,
    text_projection: Vec<f32>,
    stack: MossStackWeights,
    vae: OwnedAdapterWeights,
    tokenizer: Tokenizer,
}

impl MossSdPipeline {
    /// Validate geometry and caller weights before any request is admitted.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        manifest: &MossManifest,
        config: MossTinyConfig,
        flow: MossFlowConfig,
        qwen_geometry: Qwen35Geometry,
        qwen_weights: Qwen35DenseWeights,
        text_projection: Vec<f32>,
        stack: MossStackWeights,
        vae: OwnedAdapterWeights,
        tokenizer: Tokenizer,
    ) -> Result<Self, SdError> {
        let conditioning = MossConditioningSpec::from_manifest(manifest)
            .map_err(|error| backend(format!("MOSS conditioning: {error}")))?;
        Self::from_spec(
            conditioning,
            manifest,
            config,
            flow,
            qwen_geometry,
            qwen_weights,
            text_projection,
            stack,
            vae,
            tokenizer,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_spec(
        conditioning: MossConditioningSpec,
        manifest: &MossManifest,
        config: MossTinyConfig,
        flow: MossFlowConfig,
        qwen_geometry: Qwen35Geometry,
        qwen_weights: Qwen35DenseWeights,
        text_projection: Vec<f32>,
        stack: MossStackWeights,
        vae: OwnedAdapterWeights,
        tokenizer: Tokenizer,
    ) -> Result<Self, SdError> {
        config
            .validate()
            .map_err(|e| backend(format!("MOSS config: {e}")))?;
        flow.validate()
            .map_err(|e| backend(format!("MOSS flow: {e}")))?;
        qwen_geometry
            .validate()
            .map_err(|e| backend(format!("Qwen geometry: {e}")))?;
        if config.width != manifest.geometry.width
            || config.latent_channels != manifest.geometry.latent_channels
        {
            return Err(backend("MOSS config must match manifest geometry"));
        }
        if stack.blocks.len() != manifest.geometry.depth {
            return Err(backend("MOSS stack depth must match manifest depth"));
        }
        if qwen_geometry.hidden != conditioning.text_width
            || qwen_geometry.max_tokens != conditioning.max_tokens
        {
            return Err(backend("Qwen geometry must match MOSS conditioning"));
        }
        let expected_projection = qwen_geometry
            .hidden
            .checked_mul(config.width)
            .ok_or_else(|| backend("text projection shape overflow"))?;
        if text_projection.len() != expected_projection {
            return Err(backend(format!(
                "text projection must hold {expected_projection} weights"
            )));
        }
        if text_projection.iter().any(|value| !value.is_finite()) {
            return Err(backend("text projection must be finite"));
        }
        Ok(Self {
            conditioning,
            config,
            flow,
            qwen_geometry,
            qwen_weights,
            text_projection,
            stack,
            vae,
            tokenizer,
        })
    }

    fn text_rows(&self, prompt: &str) -> Result<Vec<f32>, SdError> {
        let bound = condition_with_qwen_prefill(
            &self.tokenizer,
            prompt,
            &self.qwen_geometry,
            &self.qwen_weights,
            self.conditioning,
        )
        .map_err(|error| backend(format!("prompt conditioning: {error}")))?;
        bound
            .project_hidden(self.config.width, &self.text_projection)
            .map_err(|error| backend(format!("text projection: {error}")))
    }
}

impl SdPipeline for MossSdPipeline {
    fn backend_id(&self) -> &'static str {
        MOSS_ASH_BACKEND_ID
    }

    fn generate(
        &self,
        req: &Txt2ImgRequest,
        cancel: &AtomicBool,
    ) -> Result<GeneratedImage, SdError> {
        reject_unsupported_conditioning(req)?;
        if req.sampler.is_some() || req.scheduler.is_some() {
            return Err(backend("MOSS flow ignores sampler and scheduler overrides"));
        }
        if cancel.load(Ordering::Acquire) {
            return Err(SdError::Cancelled);
        }
        let edge = req.width.max(req.height);
        if edge > MAX_EDGE {
            return Err(SdError::TooLarge { edge });
        }
        if req.width == 0 || req.height == 0 {
            return Err(backend("image dimensions must be positive"));
        }
        if !req.width.is_multiple_of(32) || !req.height.is_multiple_of(32) {
            return Err(backend("MOSS VAE requires dimensions divisible by 32"));
        }
        let steps =
            usize::try_from(req.steps).map_err(|_| backend("steps exceed platform usize"))?;
        let flow = MossFlowConfig {
            steps,
            shift: self.flow.shift,
            cfg: req.cfg_scale.unwrap_or(self.flow.cfg),
        };
        flow.validate()
            .map_err(|error| backend(format!("MOSS flow: {error}")))?;
        let packed_h = (req.height / 32) as usize;
        let packed_w = (req.width / 32) as usize;
        if self
            .config
            .image_sites()
            .map_err(|e| backend(format!("MOSS grid: {e}")))?
            != packed_h * packed_w
        {
            return Err(backend("MOSS config grid must match request latent grid"));
        }
        let need_negative = (flow.cfg - 1.0).abs() > f32::EPSILON;
        let negative_prompt = req
            .negative_prompt
            .as_deref()
            .filter(|prompt| !prompt.is_empty());
        let positive = self.text_rows(&req.prompt)?;
        let negative = if need_negative {
            let prompt = negative_prompt
                .ok_or_else(|| backend("MOSS requires a non-empty negative prompt"))?;
            self.text_rows(prompt)?
        } else {
            Vec::new()
        };
        let noise_len = self
            .config
            .image_sites()
            .map_err(|e| backend(format!("MOSS grid: {e}")))?
            .checked_mul(self.config.latent_channels)
            .ok_or_else(|| backend("latent length overflow"))?;
        let noise = seeded_uniform_noise(noise_len, req.seed)
            .map_err(|error| backend(format!("latent noise: {error}")))?;
        let stop = |_index| cancel.load(Ordering::Acquire);
        let skip = negative_skip_layers_for_depth(self.stack.blocks.len());
        let (velocity, _trace) = run_projected_stacked_flow(
            &noise,
            &positive,
            &negative,
            &self.config,
            &self.stack,
            &flow,
            &skip,
            stop,
        )
        .map_err(|error: VkError| backend(format!("MOSS flow: {error}")))?;
        let shapes = vae_geometry(1, packed_h, packed_w)
            .map_err(|error| backend(format!("VAE geometry: {error}")))?;
        let pixels = decode_synthetic(&velocity, &shapes, &self.vae.borrowed())
            .map_err(|error| backend(format!("VAE decode: {error}")))?;
        let rgba = rgba(&pixels, req.width as usize, req.height as usize)?;
        Ok(GeneratedImage {
            width: req.width,
            height: req.height,
            rgba,
        })
    }
}

#[cfg(test)]
#[path = "moss_pipeline/tests.rs"]
mod tests;
