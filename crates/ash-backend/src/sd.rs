//! `SdPipeline` impl for the direct-Vulkan path.
//!
//! [`AshSdPipeline`] validates the request, device and checkpoint container
//! before sampling, then runs two `UNet` passes per step (conditional and
//! unconditional) and blends their epsilon predictions with CFG. DDIM/discrete
//! keeps its kernel; Euler-a and DPM++ 2M dispatch to the landed host step
//! functions over a sigma grid. Other names are refused by name. The shortcut [`honkbox_sd_core::SdCppPipeline`]
//! stays the default backend; callers swap the constructor, never the call
//! sites.

use crate::{
    VkError,
    checkpoint::CheckpointMap,
    checkpoint_family::{self, CheckpointFamily},
    clip_checkpoint::{ClipTensors, SD15_CLIP},
    conditioning::Cfg,
    ddim_sampler::DdimSampler,
    device::{CapacityRequirements, VulkanDevice},
    model::{ModelSpec, Op},
    model_spec::{SD15_REDUCED, validate},
    prompt,
    sampler::{dpmpp_2m_step, euler_a_step, seeded_gaussian_noise, seeded_uniform_noise},
    sampler_plan::{self, SamplerKernel},
    shape_infer::{ShapeError, UnetShapes, infer},
    text_conditioning::TextConditioner,
    unet_checkpoint::decode,
    unet_real::{UnetReal, UnetRealWeights},
    vae_real::{VaeReal, VaeRealWeights},
};
use honkbox_sd_core::{GeneratedImage, MAX_EDGE, SdError, SdPipeline, Txt2ImgRequest};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

#[path = "sampler_defaults.rs"]
mod sampler_defaults;
#[path = "sd/stage_timing.rs"]
mod stage_timing;
use stage_timing::StageClock;
pub use stage_timing::StageTimings;

/// Sidecar/backend tag for the experimental direct-Vulkan SD path.
pub const ASH_SD_BACKEND_ID: &str = "ash-sd";

/// Direct-Vulkan SD pipeline skeleton — the eventual swap-in replacement for
/// [`honkbox_sd_core::SdCppPipeline`].
///
/// Same trait seam as the other backends: the server holds
/// `Box<dyn SdPipeline>` and only the constructor branches on the feature.
#[derive(Debug)]
pub struct AshSdPipeline {
    device: Arc<VulkanDevice>,
    model_path: PathBuf,
    vocab_dir: Option<PathBuf>,
}

/// Passes the first checkpoints will use. Grows with the kernel inventory.
pub const SD_OPS: &[Op] = &[
    Op::ElementwiseAdd,
    Op::MatMul,
    Op::Softmax,
    Op::Attention,
    Op::LayerNorm,
    Op::Conv2d,
    Op::Silu,
    Op::GroupNorm,
    Op::SamplingStep,
    Op::ClassifierFreeGuidance,
    Op::EmbeddingGather,
    Op::Gelu,
    Op::Transpose,
];

const SD_SPEC: ModelSpec = ModelSpec {
    name: "sd15-ash",
    ops: SD_OPS,
};

impl AshSdPipeline {
    /// Bind the execution device and the already-resolved checkpoint path.
    pub fn new(device: Arc<VulkanDevice>, model_path: PathBuf) -> Self {
        Self::new_with_vocab_dir(device, model_path, None)
    }

    /// Same seam with an explicit CLIP tokenizer asset directory.
    pub fn new_with_vocab_dir(
        device: Arc<VulkanDevice>,
        model_path: PathBuf,
        vocab_dir: Option<PathBuf>,
    ) -> Self {
        Self {
            device,
            model_path,
            vocab_dir,
        }
    }

    /// The device this pipeline will execute on.
    pub fn device(&self) -> &VulkanDevice {
        &self.device
    }

    /// Admission gate: call before any model load is reserved on this
    /// pipeline, so an unsupported device is named before work is queued.
    pub fn admit(&self, req: &CapacityRequirements) -> Result<(), crate::VkError> {
        self.device.info.admit(req)
    }
}

/// `UNet` input convolution — present in SD 1.x/2.x and SDXL safetensors.
const UNET_INPUT_TENSOR: &str = "model.diffusion_model.input_blocks.0.0.weight";
/// Latent channels the diffusion backbone consumes.
const LATENT_CHANNELS: usize = 4;
/// CLIP sequence length used by SD 1.5.
const CLIP_TOKENS: usize = 77;
/// CLIP EOS token id used for padding and pooling.
const CLIP_EOS: u32 = 49407;
/// CLIP vocabulary size and hidden width.
const CLIP_VOCAB: usize = 49408;
const CLIP_DIM: usize = 768;
/// Discrete diffusion steps baked into the SD 1.5 alpha schedule.
const DIFFUSION_STEPS: usize = 1000;
/// Default classifier-free guidance scale.
const DEFAULT_CFG: f32 = 7.0;
/// Sentinel used to translate a mid-run cancel into `SdError::Cancelled`.
const CANCELLED: &str = "ash-sd: cancelled";

fn validate_unet_input(map: &CheckpointMap) -> Result<(), String> {
    let tensor = map
        .get(UNET_INPUT_TENSOR)
        .ok_or_else(|| format!("missing UNet input tensor '{UNET_INPUT_TENSOR}'"))?;
    if tensor.shape.len() != 4
        || tensor.shape[1] != LATENT_CHANNELS
        || tensor.shape[2] != 3
        || tensor.shape[3] != 3
    {
        return Err(format!(
            "UNet input tensor '{UNET_INPUT_TENSOR}' has shape {:?}, expected [*, 4, 3, 3]",
            tensor.shape
        ));
    }
    if !matches!(tensor.dtype.as_str(), "F32" | "F16" | "BF16") {
        return Err(format!(
            "UNet input tensor '{UNET_INPUT_TENSOR}' has dtype {}",
            tensor.dtype
        ));
    }
    Ok(())
}

/// Reject checkpoints that cannot be loaded before any GPU work is queued.
///
/// Safetensors gets a real tensor-map check: the `UNet` input must exist with
/// the expected NCHW shape and a floating dtype. GGUF has no safetensors map,
/// so it is refused by name instead of passing admission with unknown weights.
fn admit_checkpoint(path: &Path) -> Result<(), SdError> {
    let fail = |msg: String| SdError::Backend(format!("checkpoint '{}': {msg}", path.display()));
    let meta = std::fs::metadata(path).map_err(|e| fail(e.to_string()))?;
    if !meta.is_file() || meta.len() == 0 {
        return Err(fail("not a non-empty file".into()));
    }
    match path
        .extension()
        .and_then(|ext| ext.to_str())
        .unwrap_or("")
        .to_ascii_lowercase()
        .as_str()
    {
        "safetensors" => {
            let map = CheckpointMap::read(path).map_err(|e| fail(e.to_string()))?;
            validate_unet_input(&map).map_err(fail)?;
        }
        "gguf" => {
            let mut file = std::fs::File::open(path).map_err(|e| fail(e.to_string()))?;
            let mut magic = [0u8; 4];
            file.read_exact(&mut magic)
                .map_err(|e| fail(format!("truncated GGUF header: {e}")))?;
            if &magic != b"GGUF" {
                return Err(fail("bad GGUF magic".into()));
            }
            return Err(fail(
                "GGUF checkpoints have no safetensors tensor map".into(),
            ));
        }
        other => return Err(fail(format!("unsupported checkpoint format '{other}'"))),
    }
    Ok(())
}

/// Validate a safetensors checkpoint against the declared model spec and
/// return the stage widths inferred from its tensor metadata.
///
/// No device is needed: this is the CLI/capability seam for checking a model
/// before reserving the GPU slot. Sampling still needs the full loader.
pub fn inspect_checkpoint(path: &Path) -> Result<UnetShapes, SdError> {
    let fail = |msg: String| SdError::Backend(format!("checkpoint '{}': {msg}", path.display()));
    let map = CheckpointMap::read(path).map_err(|e| fail(e.to_string()))?;
    validate(&SD15_REDUCED, &map).map_err(|e| fail(e.to_string()))?;
    infer(&SD15_REDUCED, &map).map_err(|e: ShapeError| fail(e.to_string()))
}

fn backend_error(message: impl std::fmt::Display) -> SdError {
    SdError::Backend(format!("ash-sd: {message}"))
}

/// Resolve the request's dispatch plan; unsupported names are refused by name.
/// `steps` still drives [`schedule`] on the named DDIM path.
fn plan_sampling_request(req: &Txt2ImgRequest) -> Result<sampler_plan::SamplerPlan, SdError> {
    sampler_defaults::plan_for(req)
}

/// Refuse conditioning the reduced SD1.5 path ignores, before any device
/// work. Precedence is fixed so a multi-field request always names the same
/// first field.
pub(crate) fn reject_unsupported_conditioning(req: &Txt2ImgRequest) -> Result<(), SdError> {
    let fields = [
        ("hires_fix", req.hires.is_some()),
        (
            "loras",
            req.loras.as_ref().is_some_and(|loras| !loras.is_empty()),
        ),
        ("init_image", req.init_image.is_some()),
        ("mask_image", req.mask_image.is_some()),
        ("strength", req.strength.is_some()),
        ("control_net", req.control_net.is_some()),
        ("control_image", req.control_image.is_some()),
        ("controlnet_strength", req.controlnet_strength.is_some()),
        ("control_type", req.control_type.is_some()),
    ];
    if let Some((field, _)) = fields.into_iter().find(|(_, present)| *present) {
        return Err(SdError::UnsupportedConditioning {
            field: field.to_owned(),
        });
    }
    Ok(())
}

/// Blend the two per-step `UNet` predictions using the existing CFG kernel.
fn guided_epsilon(
    guidance: &Cfg,
    conditional: &[f32],
    unconditional: &[f32],
    scale: f32,
) -> Result<Vec<f32>, VkError> {
    guidance.run(conditional, unconditional, scale)
}

/// Translate a mid-run cancel into `SdError::Cancelled`, preserving other
/// sampling errors verbatim for the caller's sidecar-free error path.
fn sampling_error(err: &VkError) -> SdError {
    if matches!(err, VkError::Device(message) if message == CANCELLED) {
        SdError::Cancelled
    } else {
        backend_error(format!("sampling: {err}"))
    }
}

/// Clean-latent prediction the host step functions consume.
///
/// The model predicts epsilon; the clean latent is the latent scaled by
/// sigma minus `sigma * epsilon`. The same CFG-guided epsilon the DDIM kernel
/// uses is converted here; no second model prediction is requested.
fn denoised_from_epsilon(latent: &[f32], epsilon: &[f32], sigma: f32) -> Result<Vec<f32>, VkError> {
    if latent.is_empty() || latent.len() != epsilon.len() || !sigma.is_finite() || sigma < 0.0 {
        return Err(VkError::Device(
            "ash-sd: invalid latent, epsilon or sigma for a host step".into(),
        ));
    }
    let scale = (1.0 + sigma * sigma).sqrt();
    Ok(latent
        .iter()
        .zip(epsilon)
        .map(|(x, eps)| scale * x - sigma * eps)
        .collect())
}

/// Walk the landed host step functions over the sigma grid.
///
/// `predict` is the same CFG-guided epsilon closure the DDIM path uses.
/// Euler-a consumes seed-derived Gaussian noise; DPM++ 2M carries its
/// previous denoised value and sigma. No approximation cache or new kernel
/// is involved, and a cancel from `predict` propagates unchanged.
fn run_host_sampler<F>(
    plan: sampler_plan::SamplerPlan,
    alphas: &[f32],
    steps: usize,
    seed: u64,
    initial_latent: &[f32],
    mut predict: F,
) -> Result<Vec<f32>, VkError>
where
    F: FnMut(&[f32], usize) -> Result<Vec<f32>, VkError>,
{
    let sigmas = plan
        .sigma_grid(alphas)
        .map_err(|err| VkError::Device(err.to_string()))?;
    if sigmas.len() != steps + 1 {
        return Err(VkError::Device(
            "ash-sd: sigma grid and timestep schedule disagree".into(),
        ));
    }
    let mut latent = initial_latent.to_vec();
    let mut old_denoised: Option<Vec<f32>> = None;
    let mut sigma_prev: Option<f32> = None;
    for index in 0..steps {
        let sigma = sigmas[index];
        let sigma_next = sigmas[index + 1];
        let epsilon = predict(&latent, index)?;
        let denoised = denoised_from_epsilon(&latent, &epsilon, sigma)?;
        latent = match plan.kernel() {
            sampler_plan::SamplerKernel::EulerA => {
                let step_index = u64::try_from(index).unwrap_or(u64::MAX);
                let noise = seeded_gaussian_noise(
                    latent.len(),
                    seed.wrapping_add(step_index).wrapping_add(1),
                )?;
                euler_a_step(&latent, &denoised, sigma, sigma_next, 1.0, Some(&noise))?
            }
            sampler_plan::SamplerKernel::Dpmpp2m => {
                let next = dpmpp_2m_step(
                    &latent,
                    &denoised,
                    old_denoised.as_deref(),
                    sigma_prev,
                    sigma,
                    sigma_next,
                )?;
                old_denoised = Some(denoised);
                sigma_prev = Some(sigma);
                next
            }
            sampler_plan::SamplerKernel::Ddim => {
                return Err(VkError::Device(
                    "ash-sd: host loop called for the DDIM kernel".into(),
                ));
            }
        };
    }
    Ok(latent)
}

/// Read the checkpoint's alpha schedule, or derive the SD 1.5 scaled-linear
/// fallback. ponytail: one host-side table; add other schedulers when a model
/// family declares one.
#[allow(clippy::cast_precision_loss)] // ponytail: index <= 999, exact in f32
fn alphas_cumprod(map: &CheckpointMap, path: &Path) -> Result<Vec<f32>, SdError> {
    if let Some(meta) = map.get_aliased("alphas_cumprod")
        && meta.shape == [DIFFUSION_STEPS]
    {
        let bytes = map.read_tensor(path, &meta.name).map_err(backend_error)?;
        let values = decode(&bytes, meta).map_err(backend_error)?;
        if values
            .iter()
            .all(|v| v.is_finite() && *v > 0.0 && *v <= 1.0)
        {
            return Ok(values);
        }
        return Err(backend_error("checkpoint alphas_cumprod is out of range"));
    }
    let (start, end) = (0.00085_f32.sqrt(), 0.012_f32.sqrt());
    let mut product = 1.0_f32;
    Ok((0..DIFFUSION_STEPS)
        .map(|index| {
            let fraction = index as f32 / (DIFFUSION_STEPS - 1) as f32;
            let beta = (start + (end - start) * fraction).powi(2);
            product *= 1.0 - beta;
            product
        })
        .collect())
}

/// Discrete timesteps and their alphas, plus the clean terminal alpha.
fn schedule(steps: u32, alphas: &[f32]) -> Result<(Vec<usize>, Vec<f32>), SdError> {
    if steps == 0 || alphas.len() != DIFFUSION_STEPS {
        return Err(backend_error(
            "steps must be positive with a 1000-step schedule",
        ));
    }
    let count = usize::try_from(steps).map_err(backend_error)?;
    let timesteps = if count == 1 {
        vec![DIFFUSION_STEPS - 1]
    } else {
        (0..count)
            .map(|index| DIFFUSION_STEPS - 1 - ((DIFFUSION_STEPS - 1) * index / (count - 1)))
            .collect()
    };
    let mut cumprod: Vec<f32> = timesteps.iter().map(|&t| alphas[t]).collect();
    cumprod.push(1.0);
    Ok((timesteps, cumprod))
}

fn latent_shape(width: u32, height: u32) -> Result<(usize, usize), SdError> {
    if width == 0 || height == 0 || !width.is_multiple_of(8) || !height.is_multiple_of(8) {
        return Err(backend_error(
            "image dimensions must be positive multiples of 8",
        ));
    }
    Ok(((height / 8) as usize, (width / 8) as usize))
}

/// NCHW `[1,3,H,W]` f32 → row-major RGBA8 with alpha 255.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // clamped to 0..=255 above
pub(crate) fn rgba(pixels: &[f32], width: usize, height: usize) -> Result<Vec<u8>, SdError> {
    let plane = width
        .checked_mul(height)
        .ok_or_else(|| backend_error("pixel overflow"))?;
    if pixels.len() != 3 * plane {
        return Err(backend_error(format!(
            "decoder returned {} floats, expected {}",
            pixels.len(),
            3 * plane
        )));
    }
    let mut out = vec![0_u8; plane * 4];
    for index in 0..plane {
        for channel in 0..3 {
            let value = (pixels[channel * plane + index] + 1.0) * 127.5;
            out[index * 4 + channel] = value.clamp(0.0, 255.0) as u8;
        }
        out[index * 4 + 3] = 255;
    }
    Ok(out)
}

fn planned_kernel_name(req: &Txt2ImgRequest) -> Option<&'static str> {
    sampler_defaults::plan_for(req)
        .ok()
        .map(|plan| plan.executed_kernel())
}

impl SdPipeline for AshSdPipeline {
    fn backend_id(&self) -> &'static str {
        ASH_SD_BACKEND_ID
    }

    fn executed_kernel(&self) -> Option<&'static str> {
        Some(sampler_plan::ASH_SD_DDIM_KERNEL)
    }

    fn executed_kernel_for(&self, req: &Txt2ImgRequest) -> Option<&'static str> {
        planned_kernel_name(req)
    }

    fn generate(
        &self,
        req: &Txt2ImgRequest,
        cancel: &AtomicBool,
    ) -> Result<GeneratedImage, SdError> {
        self.run(req, cancel, None)
    }
}

/// The stage-timed seam of [`AshSdPipeline`].
impl AshSdPipeline {
    /// [`SdPipeline::generate`] plus the wall-clock [`StageTimings`] of the
    /// three pipeline stages: the same code path with identical output. The
    /// spans are operator diagnostics (the parity harnesses print them),
    /// never a gate.
    pub fn generate_with_timings(
        &self,
        req: &Txt2ImgRequest,
        cancel: &AtomicBool,
    ) -> Result<(GeneratedImage, StageTimings), SdError> {
        let mut timings = StageTimings::default();
        let image = self.run(req, cancel, Some(&mut timings))?;
        Ok((image, timings))
    }

    /// The `generate` body, recording each stage span into `timings` when a
    /// sink is attached.
    #[allow(clippy::too_many_lines)] // one linear load → encode → sample → decode pipeline
    fn run(
        &self,
        req: &Txt2ImgRequest,
        cancel: &AtomicBool,
        mut timings: Option<&mut StageTimings>,
    ) -> Result<GeneratedImage, SdError> {
        reject_unsupported_conditioning(req)?;
        let edge = req.width.max(req.height);
        if edge > MAX_EDGE {
            return Err(SdError::TooLarge { edge });
        }
        if req.width == 0 || req.height == 0 {
            return Err(SdError::Backend("image dimensions must be positive".into()));
        }
        if cancel.load(Ordering::Acquire) {
            return Err(SdError::Cancelled);
        }
        let plan = plan_sampling_request(req)?;
        SD_SPEC.validate(&self.device.info).map_err(|e| {
            SdError::Backend(format!(
                "{}: device cannot host model: {e}",
                self.backend_id()
            ))
        })?;
        admit_checkpoint(&self.model_path)?;
        let (latent_height, latent_width) = latent_shape(req.width, req.height)?;
        // ponytail: reduced UNet/VAE path assumes square latents; generalize
        // square_side() in both modules before accepting arbitrary WxH.
        if latent_height != latent_width {
            return Err(backend_error(
                "reduced ash path supports square latents only",
            ));
        }
        let map = CheckpointMap::read(&self.model_path).map_err(backend_error)?;
        match checkpoint_family::detect(&map) {
            CheckpointFamily::Sd15 => {}
            other => {
                return Err(backend_error(format!(
                    "only SD 1.5 checkpoints are supported, found {}",
                    other.label()
                )));
            }
        }
        if cancel.load(Ordering::Acquire) {
            return Err(SdError::Cancelled);
        }
        let text_encoder_clock = StageClock::start(timings.as_deref_mut());
        let tokenizer = prompt::tokenizer_from(self.vocab_dir.as_deref()).map_err(backend_error)?;
        let positive = prompt::pad_ids(
            tokenizer
                .encode(&req.prompt, usize::MAX)
                .map_err(backend_error)?
                .ids,
            CLIP_TOKENS,
            CLIP_EOS,
        );
        let negative = prompt::pad_ids(
            tokenizer
                .encode(req.negative_prompt.as_deref().unwrap_or(""), usize::MAX)
                .map_err(backend_error)?
                .ids,
            CLIP_TOKENS,
            CLIP_EOS,
        );
        let clip =
            ClipTensors::load(&map, &self.model_path, SD15_CLIP, 1e-5).map_err(backend_error)?;
        let conditioner =
            TextConditioner::new(Arc::clone(&self.device), SD15_CLIP.layers, SD15_CLIP.heads)
                .map_err(|e| backend_error(format!("text encoder: {e}")))?;
        let scale = req.cfg_scale.unwrap_or(DEFAULT_CFG);
        let context = conditioner
            .condition(&positive, &negative, &clip.weights(), CLIP_VOCAB, CLIP_DIM)
            .map_err(|e| backend_error(format!("conditioning: {e}")))?;
        text_encoder_clock.stop(|spans, elapsed| spans.text_encoder = elapsed);
        if cancel.load(Ordering::Acquire) {
            return Err(SdError::Cancelled);
        }
        let unet_clock = StageClock::start(timings.as_deref_mut());
        let unet_weights = UnetRealWeights::load(&map, &self.model_path).map_err(backend_error)?;
        let vae_weights = VaeRealWeights::load(&map, &self.model_path).map_err(backend_error)?;
        let unet = UnetReal::new(Arc::clone(&self.device))
            .map_err(|e| backend_error(format!("unet: {e}")))?;
        let vae = VaeReal::new(Arc::clone(&self.device))
            .map_err(|e| backend_error(format!("vae: {e}")))?;
        let guidance =
            Cfg::new(Arc::clone(&self.device)).map_err(|e| backend_error(format!("cfg: {e}")))?;
        let alphas = alphas_cumprod(&map, &self.model_path)?;
        let (timesteps, cumprod) = schedule(req.steps, &alphas)?;
        let noise = seeded_uniform_noise(LATENT_CHANNELS * latent_height * latent_width, req.seed)
            .map_err(|e| backend_error(format!("latent noise: {e}")))?;
        // One prediction closure serves both kernels: DDIM's GPU step and the
        // landed host step functions consume the same CFG-guided epsilon.
        let mut predict = |current: &[f32], index: usize| -> Result<Vec<f32>, VkError> {
            if cancel.load(Ordering::Acquire) {
                return Err(VkError::Device(CANCELLED.into()));
            }
            let timestep = timesteps[index];
            let cond = unet.predict(current, timestep, context.positive(), &unet_weights)?;
            let uncond = unet.predict(current, timestep, context.negative(), &unet_weights)?;
            guided_epsilon(&guidance, &cond, &uncond, scale)
        };
        let latent = match plan.kernel() {
            SamplerKernel::Ddim => {
                let sampler = DdimSampler::new(Arc::clone(&self.device))
                    .map_err(|e| backend_error(format!("sampler: {e}")))?;
                sampler
                    .run(&noise, &cumprod, &mut predict)
                    .map_err(|err| sampling_error(&err))?
            }
            SamplerKernel::EulerA | SamplerKernel::Dpmpp2m => run_host_sampler(
                plan,
                &alphas,
                timesteps.len(),
                req.seed,
                &noise,
                &mut predict,
            )
            .map_err(|err| sampling_error(&err))?,
        };
        unet_clock.stop(|spans, elapsed| spans.unet = elapsed);
        let vae_decode_clock = StageClock::start(timings);
        let decoded = vae
            .decode_with_retry(
                &latent,
                latent_height,
                latent_width,
                &vae_weights,
                crate::vae_tiling::VaeTileConfig::default(),
                crate::vae_tiling::VaeDecodeBudget::sd15(None),
            )
            .map_err(|e| backend_error(format!("vae: {e}")))?;
        vae_decode_clock.stop(|spans, elapsed| spans.vae_decode = elapsed);
        Ok(GeneratedImage {
            width: req.width,
            height: req.height,
            rgba: rgba(&decoded.pixels, latent_width * 8, latent_height * 8)?,
        })
    }
}

// The seam contract (`SdPipeline: Send + Sync`) must keep holding as fields
// grow.
const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<AshSdPipeline>();
};

#[cfg(test)]
#[path = "sd/tests.rs"]
mod tests;
