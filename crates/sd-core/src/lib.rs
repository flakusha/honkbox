//! Diffusion pipeline (samplers, schedulers, recipes); sync only, no HTTP/DB.
//!
//! Two backends behind the real [`SdPipeline`] seam: [`StubPipeline`] (deterministic
//! STUB pixels, a pure function of the seed) and [`SdCppPipeline`] (real txt2img via
//! `diffusion-rs` / stable-diffusion.cpp on a caller-provided checkpoint file).
//! Callers swap the constructor, never the call sites.

use std::fmt;
use std::path::PathBuf;

use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::time::Duration;

use diffusion_rs::api::{
    ConfigBuilder, LoraSpec, ModelConfigBuilder, SampleMethod, Scheduler as VendorScheduler,
    parse_control_type,
};

/// Longest image edge in pixels accepted by the stub backend.
pub const MAX_EDGE: u32 = 2048;

/// Reject zero-width or zero-height requests at the pipeline seam.
/// A zero edge has no pixels: the stub's row chunking would panic on an
/// empty chunk, and the vendor backend cannot render an empty frame.
fn check_dimensions(width: u32, height: u32) -> Result<(), SdError> {
    if width == 0 || height == 0 {
        return Err(SdError::Backend(
            "image dimensions must be positive".to_owned(),
        ));
    }
    Ok(())
}

/// Default sampler recorded in bundle sidecars when a request omits one.
pub const SAMPLER: &str = "euler";
/// Default scheduler recorded in bundle sidecars when a request omits one.
pub const SCHEDULER: &str = "normal";

/// One resolved generation recipe: the values a curated recipe or a backend
/// default supplies. Kept here so the server and Ash backend cannot drift
/// into two SD1.5 defaults.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Recipe {
    /// Sampler selection.
    pub sampler: Sampler,
    /// Denoiser sigma schedule.
    pub scheduler: Scheduler,
    /// Classifier-free guidance scale.
    pub cfg_scale: f32,
    /// Diffusion step count.
    pub steps: u32,
}

/// Canonical SD1.5 recipe: the vendor/HTTP defaults (euler, discrete, 20
/// steps, CFG 7). The Ash backend keeps the euler name on its unchanged DDIM
/// kernel; the sidecar records the kernel that actually ran.
pub const SD15_RECIPE: Recipe = Recipe {
    sampler: Sampler::Euler,
    scheduler: Scheduler::Discrete,
    cfg_scale: 7.0,
    steps: 20,
};

/// Vendor default img2img denoise strength (stable-diffusion.cpp
/// `--strength`, 0.75); also the HTTP-surface default when a request omits
/// `strength`.
pub const IMG2IMG_STRENGTH: f32 = 0.75;

/// Vendor default `ControlNet` guidance strength (stable-diffusion.cpp
/// `--control-strength`, 0.9); also the HTTP-surface default when a request
/// omits `controlnet_strength`.
pub const CONTROLNET_STRENGTH: f32 = 0.9;

/// The engine's `ControlNet` conditioning type (`stable-diffusion.h`
/// `sd_control_type_t`: what the request's control image depicts).
/// Re-exported so callers thread the exact vendor value into
/// [`Txt2ImgRequest::control_type`] without naming the vendor crate.
pub use diffusion_rs::api::sd_control_type_t;

/// Resolve a `ControlNet` type by the engine's name or alias (`none`,
/// `openpose`, `depth`, `scribble`, `canny`, `normal`, `segment`, `tile`,
/// `repaint`, plus engine aliases like `lineart`/`hed`/`mlsd`): `None` = a
/// name the engine does not know. The name table lives in the vendor
/// (`str_to_sd_control_type`), so HTTP validation and the engine can never
/// disagree about what is accepted.
#[must_use]
pub fn control_type_from_name(name: &str) -> Option<sd_control_type_t> {
    parse_control_type(name)
}

/// Sampler selection, mirroring the vendor `SampleMethod` C enum exactly
/// (wire names are the sd.cpp CLI spellings, e.g. `dpm++2m`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sampler {
    /// `euler` — Euler.
    Euler,
    /// `euler_a` — Euler ancestral.
    EulerA,
    /// `heun` — Heun 2nd-order.
    Heun,
    /// `dpm2` — DPM-Solver 2nd-order.
    Dpm2,
    /// `dpm++2s_a` — DPM++ 2S ancestral.
    Dpmpp2sA,
    /// `dpm++2m` — DPM++ 2M.
    Dpmpp2m,
    /// `dpm++2mv2` — DPM++ 2M v2.
    Dpmpp2mV2,
    /// `ipndm` — Improved pseudo-numerical DPM.
    Ipndm,
    /// `ipndm_v` — Improved pseudo-numerical DPM v-series.
    IpndmV,
    /// `lcm` — Latent consistency model sampling.
    Lcm,
    /// `ddim_trailing` — DDIM with trailing timesteps.
    DdimTrailing,
    /// `tcd` — Trajectory consistency distillation.
    Tcd,
    /// `res_multistep` — Residual multistep.
    ResMultistep,
    /// `res_2s` — Residual multistep 2S ancestral.
    Res2s,
    /// `er_sde` — Extended reverse-time SDE.
    ErSde,
    /// `euler_cfg_pp` — Euler with CFG++ rescaling.
    EulerCfgPp,
    /// `euler_a_cfg_pp` — Euler ancestral with CFG++ rescaling.
    EulerACfgPp,
    /// `euler_ge` — Euler with gradient estimation.
    EulerGe,
    /// `dpm++2m_sde` — DPM++ 2M SDE.
    Dpmpp2mSde,
    /// `dpm++2m_sde_bt` — DPM++ 2M SDE with Brownian tree.
    Dpmpp2mSdeBt,
    /// `lms` — Linear multistep.
    Lms,
}

/// Every accepted sampler wire name, in enum order (sd.cpp CLI spellings).
pub const SAMPLER_NAMES: &[&str] = &[
    "euler",
    "euler_a",
    "heun",
    "dpm2",
    "dpm++2s_a",
    "dpm++2m",
    "dpm++2mv2",
    "ipndm",
    "ipndm_v",
    "lcm",
    "ddim_trailing",
    "tcd",
    "res_multistep",
    "res_2s",
    "er_sde",
    "euler_cfg_pp",
    "euler_a_cfg_pp",
    "euler_ge",
    "dpm++2m_sde",
    "dpm++2m_sde_bt",
    "lms",
];

impl Sampler {
    /// Parse a wire name ([`SAMPLER_NAMES`]); `None` = unknown name (the
    /// HTTP surface turns this into a 400 naming the culprit and listing
    /// the accepted values).
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "euler" => Self::Euler,
            "euler_a" => Self::EulerA,
            "heun" => Self::Heun,
            "dpm2" => Self::Dpm2,
            "dpm++2s_a" => Self::Dpmpp2sA,
            "dpm++2m" => Self::Dpmpp2m,
            "dpm++2mv2" => Self::Dpmpp2mV2,
            "ipndm" => Self::Ipndm,
            "ipndm_v" => Self::IpndmV,
            "lcm" => Self::Lcm,
            "ddim_trailing" => Self::DdimTrailing,
            "tcd" => Self::Tcd,
            "res_multistep" => Self::ResMultistep,
            "res_2s" => Self::Res2s,
            "er_sde" => Self::ErSde,
            "euler_cfg_pp" => Self::EulerCfgPp,
            "euler_a_cfg_pp" => Self::EulerACfgPp,
            "euler_ge" => Self::EulerGe,
            "dpm++2m_sde" => Self::Dpmpp2mSde,
            "dpm++2m_sde_bt" => Self::Dpmpp2mSdeBt,
            "lms" => Self::Lms,
            _ => return None,
        })
    }

    /// Wire name ([`SAMPLER_NAMES`] spelling) for sidecar recording.
    pub fn name(self) -> &'static str {
        SAMPLER_NAMES[self as usize]
    }
}

/// Scheduler (denoiser sigma schedule) selection, mirroring the vendor
/// `Scheduler` C enum exactly (sd.cpp CLI spellings).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scheduler {
    /// `discrete` — discrete sigma schedule (the fixed recipe's `normal`).
    Discrete,
    /// `karras` — Karras sigma schedule.
    Karras,
    /// `exponential` — exponential sigma schedule.
    Exponential,
    /// `ays` — align your steps schedule.
    Ays,
    /// `gits` — gradient estimation noise schedule.
    Gits,
    /// `sgm_uniform` — SGM uniform schedule.
    SgmUniform,
    /// `simple` — simple linear schedule.
    Simple,
    /// `smoothstep` — smoothstep schedule.
    Smoothstep,
    /// `kl_optimal` — KL-optimal schedule.
    KlOptimal,
    /// `lcm` — latent-consistency-model schedule.
    Lcm,
    /// `bong_tangent` — Bong tangent schedule.
    BongTangent,
    /// `ltx2` — LTX-2 schedule.
    Ltx2,
    /// `logit_normal` — logit-normal schedule.
    LogitNormal,
    /// `flux2` — Flux 2 schedule.
    Flux2,
    /// `flux` — Flux schedule.
    Flux,
    /// `beta` — beta-distribution schedule.
    Beta,
    /// `llada_image` — LLaDA-image schedule.
    LladaImage,
}

/// Every accepted scheduler wire name, in enum order. Note: the fixed
/// recipe's recorded name `normal` ([`SCHEDULER`]) IS the vendor's
/// `DISCRETE` schedule — wire spellings follow sd.cpp, where `discrete`
/// is the default denoiser schedule for txt2img.
pub const SCHEDULER_NAMES: &[&str] = &[
    "discrete",
    "karras",
    "exponential",
    "ays",
    "gits",
    "sgm_uniform",
    "simple",
    "smoothstep",
    "kl_optimal",
    "lcm",
    "bong_tangent",
    "ltx2",
    "logit_normal",
    "flux2",
    "flux",
    "beta",
    "llada_image",
];

impl Scheduler {
    /// Parse a wire name ([`SCHEDULER_NAMES`]); `None` = unknown name.
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "discrete" => Self::Discrete,
            "karras" => Self::Karras,
            "exponential" => Self::Exponential,
            "ays" => Self::Ays,
            "gits" => Self::Gits,
            "sgm_uniform" => Self::SgmUniform,
            "simple" => Self::Simple,
            "smoothstep" => Self::Smoothstep,
            "kl_optimal" => Self::KlOptimal,
            "lcm" => Self::Lcm,
            "bong_tangent" => Self::BongTangent,
            "ltx2" => Self::Ltx2,
            "logit_normal" => Self::LogitNormal,
            "flux2" => Self::Flux2,
            "flux" => Self::Flux,
            "beta" => Self::Beta,
            "llada_image" => Self::LladaImage,
            _ => return None,
        })
    }

    /// Wire name for sidecar recording.
    pub fn name(self) -> &'static str {
        SCHEDULER_NAMES[self as usize]
    }
}

/// One resolved `LoRA` adapter for a generation: an absolute weight-file
/// path (resolved by `server` from a catalog slug) plus its multiplier.
#[derive(Debug, Clone)]
pub struct LoraRef {
    /// Absolute path to the `LoRA` weight file.
    pub path: PathBuf,
    /// Multiplier applied to the adapter delta (`1.0` = as-trained; the
    /// accepted HTTP range is documented on the DTO).
    pub strength: f32,
}

/// Hires-fix second pass: the vendor's native two-pass upscale (generate at
/// the base size, interpolate the latent up to the target, re-denoise at
/// [`HiresFix::denoising_strength`]; stable-diffusion.cpp `sd_hires_params_t`
/// with the latent upscaler). An explicit `target` wins over `scale`.
/// Only the real [`SdCppPipeline`] honors it; [`StubPipeline`] ignores it
/// like the other backend-only fields.
#[derive(Debug, Clone, PartialEq)]
pub struct HiresFix {
    /// Upscale factor over the base size when `target` is `None`.
    pub scale: f32,
    /// Explicit target `(width, height)` in pixels; `None` = base * scale.
    pub target: Option<(u32, u32)>,
    /// Second-pass denoising strength in `(0, 1]`.
    pub denoising_strength: f32,
    /// ESRGAN weight file for the model-backed upscale;
    /// `None` = latent interpolation (byte-identical to the latent-only pass).
    pub upscaler_model: Option<PathBuf>,
}

/// Final hires-fix output `(width, height)`: the explicit target when set,
/// otherwise the base size scaled and rounded to nearest (minimum 1 px;
/// an absurd scale clamps to `u32::MAX` per edge — the HTTP surface caps
/// targets at [`MAX_EDGE`] long before that).
pub fn hires_target(base: (u32, u32), fix: &HiresFix) -> (u32, u32) {
    if let Some(target) = fix.target {
        target
    } else {
        let edge = |v: u32| {
            let scaled = (f64::from(v) * f64::from(fix.scale)).round().max(1.0);
            // Upstream validates the scale into [1.0, 4.0], so the rounded
            // product is a small positive integer; the >= 1 floor keeps the
            // cast sign-safe.
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let pixels = scaled as u32;
            pixels
        };
        (edge(base.0), edge(base.1))
    }
}

/// Explicit VAE tiling policy for a real-backend render: tiled encode/decode
/// keeps the per-allocation size bounded, which is what lets a 1024² fp16
/// VAE decode fit a consumer GPU. [`VaeTiling::vendor_default`] is the policy
/// honkbox has always run implicitly (tiling on, the vendor 32x32 px tile,
/// 0.5 overlap), so omitting a policy stays byte-identical.
///
/// Tile edges are IMAGE pixels (not latent): the pinned engine divides them
/// by the VAE scale factor to get latent tiles (`vae.hpp` `get_tile_sizes`),
/// and its overlap is a fraction of the tile, clamped to `[0, 0.5]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VaeTiling {
    /// Whether the VAE encode/decode runs tiled at all.
    pub enabled: bool,
    /// Tile `(width, height)` in image pixels.
    pub tile: (u32, u32),
    /// Tile overlap as a fraction of the tile size.
    pub overlap: f32,
}

impl VaeTiling {
    /// Smallest accepted tile edge, in image pixels: the engine floors the
    /// latent tile at 4 and the SD-family VAE upsamples by 8, so a smaller
    /// tile is silently raised anyway.
    pub const MIN_TILE: u32 = 32;
    /// Largest accepted tile edge: the generation cap ([`MAX_EDGE`]) — a
    /// larger tile cannot cover more than the biggest legal image.
    pub const MAX_TILE: u32 = MAX_EDGE;
    /// Tile edges must be a multiple of the VAE latent factor (8 for the
    /// SD-family VAEs honkbox serves) to align with latent boundaries.
    pub const TILE_ALIGN: u32 = 8;
    /// Largest accepted overlap fraction: the engine clamps `target_overlap`
    /// to `[0, 0.5]`, so accepting more would promise what it silently drops.
    pub const MAX_OVERLAP: f32 = 0.5;

    /// The policy honkbox has always run implicitly: tiling on, the vendor
    /// default 32x32 px tile and 0.5 overlap. Requests that omit a policy
    /// resolve here, keeping every existing render byte-identical.
    #[must_use]
    pub const fn vendor_default() -> Self {
        Self {
            enabled: true,
            tile: (32, 32),
            overlap: 0.5,
        }
    }

    /// Range-check the policy against what the engine actually honors:
    /// finite overlap in `[0, 0.5]`, and tile edges in
    /// `[MIN_TILE, MAX_TILE]` that are multiples of [`TILE_ALIGN`].
    pub fn validate(self) -> Result<(), SdError> {
        if !self.overlap.is_finite() || !(0.0..=Self::MAX_OVERLAP).contains(&self.overlap) {
            return Err(SdError::InvalidTiling(format!(
                "overlap {} outside [0, 0.5] (the engine clamps above 0.5)",
                self.overlap
            )));
        }
        for (axis, edge) in [("width", self.tile.0), ("height", self.tile.1)] {
            if !(Self::MIN_TILE..=Self::MAX_TILE).contains(&edge) {
                return Err(SdError::InvalidTiling(format!(
                    "tile {axis} {edge} outside [{}, {}] px",
                    Self::MIN_TILE,
                    Self::MAX_TILE
                )));
            }
            if !edge.is_multiple_of(Self::TILE_ALIGN) {
                return Err(SdError::InvalidTiling(format!(
                    "tile {axis} {edge} is not a multiple of {} (the VAE latent factor)",
                    Self::TILE_ALIGN
                )));
            }
        }
        Ok(())
    }
}

/// Minimal txt2img request crossing the `server` → `sd-core` seam. The same
/// struct carries img2img/inpaint inputs: `init_image` present switches the
/// real backend to img2img (mask optional), and `control_image` +
/// `control_net` present together switch it to a ControlNet-conditioned
/// generation; the stub honestly ignores all four image-input fields.
#[derive(Debug, Clone)]
pub struct Txt2ImgRequest {
    /// Text prompt.
    pub prompt: String,
    /// RNG seed; same seed = byte-identical output from the stub.
    pub seed: u64,
    /// Diffusion steps.
    pub steps: u32,
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Registry slug (e.g. `comfy:checkpoints/sdxl.safetensors`).
    pub model_slug: String,
    /// Optional text-encoder slug (resolved by `server`); feeds the `llm`
    /// (Qwen-VL-class) slot the new archs (krea2/moss/anima/qwen-2.1) read.
    /// `None` = single-file checkpoint with bundled encoders (e.g. SDXL).
    pub clip: Option<PathBuf>,
    /// Optional standalone VAE slug (resolved by `server`); `None` = VAE
    /// bundled in (or converted from) the diffusion checkpoint.
    pub vae: Option<PathBuf>,
    /// Sampler override; `None` = the fixed recipe ([`SAMPLER`], euler).
    pub sampler: Option<Sampler>,
    /// Scheduler override; `None` = the fixed recipe (`normal`/discrete).
    pub scheduler: Option<Scheduler>,
    /// CFG guidance override; `None` = the fixed recipe default (7.0).
    pub cfg_scale: Option<f32>,
    /// Negative prompt; `None`/empty = none (vendor default `""`).
    pub negative_prompt: Option<String>,
    /// Per-request `LoRA` adapters; `None` = none. All entries must share one
    /// parent directory (the vendor applies a single `LoRA` dir per model
    /// config) — `server` enforces that at slug-resolution time.
    pub loras: Option<Vec<LoraRef>>,
    /// img2img input image (PNG file path); `None` = txt2img.
    pub init_image: Option<PathBuf>,
    /// Inpaint mask (PNG file path); requires [`Txt2ImgRequest::init_image`].
    pub mask_image: Option<PathBuf>,
    /// img2img denoise strength in `(0, 1]`; `None` = the vendor default
    /// [`IMG2IMG_STRENGTH`]. Only meaningful with [`Txt2ImgRequest::init_image`].
    pub strength: Option<f32>,
    /// Optional hires-fix second pass (see [`HiresFix`]); `None` = single-pass
    /// generation. Only [`SdCppPipeline`] honors it; the stub ignores it.
    pub hires: Option<HiresFix>,
    /// `ControlNet` weights file (resolved by `server` from a `controlnet`
    /// catalog slug). `Some` switches the real backend to a
    /// ControlNet-conditioned generation and REQUIRES
    /// [`Txt2ImgRequest::control_image`]: weights alone condition nothing,
    /// so a lone half is a generation error, not a silent no-op.
    pub control_net: Option<PathBuf>,
    /// `ControlNet` conditioning image (PNG bytes); requires
    /// [`Txt2ImgRequest::control_net`]. The real backend writes it to a temp
    /// file (the vendor reads every image input from a path) and the engine
    /// resizes it to the generation size; the image is applied as-is, the
    /// way a preprocessed conditioning map arrives from a client.
    pub control_image: Option<Vec<u8>>,
    /// `ControlNet` guidance strength in `(0, 1]`; `None` = the vendor default
    /// [`CONTROLNET_STRENGTH`]. Only meaningful with
    /// [`Txt2ImgRequest::control_image`].
    pub controlnet_strength: Option<f32>,
    /// `ControlNet` conditioning type (the engine's `--control-type`: what
    /// the conditioning image depicts). `None` = the vendor default `none`,
    /// where the image rides along as a plain preprocessed map (classic
    /// `ControlNet`s work that way); a union `ControlNet` REQUIRES a named
    /// type and the engine refuses to run without one. Only meaningful with
    /// [`Txt2ImgRequest::control_net`] + [`Txt2ImgRequest::control_image`].
    pub control_type: Option<sd_control_type_t>,
}

/// RGBA8 image produced by [`SdPipeline::generate`].
#[derive(Debug, Clone)]
pub struct GeneratedImage {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// `width * height * 4` bytes, row-major RGBA.
    pub rgba: Vec<u8>,
}

/// Failures from [`SdPipeline::generate`] or PNG encoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SdError {
    /// Longest edge exceeds [`MAX_EDGE`].
    TooLarge {
        /// The offending `width.max(height)`.
        edge: u32,
    },
    /// VAE tiling policy outside the ranges the engine honors.
    InvalidTiling(String),
    /// Image encoding failed.
    Encode(String),
    /// Real-backend failure (config build, `gen_img`, file IO).
    Backend(String),
    /// Conditioning requested by the caller that this pipeline ignores.
    /// Refusing it avoids returning an image rendered without what was asked.
    UnsupportedConditioning {
        /// Name of the first unsupported request field.
        field: String,
    },
    /// A cancel was requested through [`SdPipeline::generate`]'s cancel
    /// flag before or during sampling: the generation stopped early and
    /// there is NO image (never a partial or "normal" render).
    Cancelled,
}

impl fmt::Display for SdError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooLarge { edge } => {
                write!(f, "image edge {edge}px exceeds cap of {MAX_EDGE}px")
            }
            Self::InvalidTiling(reason) => write!(f, "invalid VAE tiling: {reason}"),
            Self::Encode(e) => write!(f, "png encode failed: {e}"),
            Self::Backend(e) => write!(f, "sd-cpp backend failed: {e}"),
            Self::UnsupportedConditioning { field } => {
                write!(
                    f,
                    "conditioning field '{field}' is not supported by this pipeline"
                )
            }
            Self::Cancelled => write!(f, "generation cancelled before completion"),
        }
    }
}

impl std::error::Error for SdError {}

/// Sync image pipeline seam; `server` codes against this trait, never a backend.
pub trait SdPipeline: Send + Sync {
    /// Sample one image; deterministic per backend contract.
    ///
    /// `cancel` is the cooperative stop flag: a backend that can honor it
    /// mid-sampling polls it while the generation runs and answers
    /// [`SdError::Cancelled`] — never a partial or normal-looking image —
    /// when the flag is observed set. A flag set before the call cancels
    /// without doing any work. Callers share one flag per job (an
    /// `Arc<AtomicBool>` handed out to the cancel endpoint).
    fn generate(
        &self,
        req: &Txt2ImgRequest,
        cancel: &AtomicBool,
    ) -> Result<GeneratedImage, SdError>;
    /// Same generation, with a `(step, total_steps)` callback for backends
    /// that can report work units. The default ignores `progress` and calls
    /// [`SdPipeline::generate`], so existing implementors need no change.
    /// Steps are backend-defined; a receiver must treat `total_steps == 0`
    /// as "no percentage available".
    fn generate_with_progress(
        &self,
        req: &Txt2ImgRequest,
        cancel: &AtomicBool,
        progress: &(dyn Fn(u32, u32) + Sync),
    ) -> Result<GeneratedImage, SdError> {
        let _ = progress;
        self.generate(req, cancel)
    }
    /// Same generation under an explicit VAE tiling policy, optionally
    /// reporting `(step, total_steps)` progress.
    ///
    /// The default refuses a non-default policy with
    /// [`SdError::UnsupportedConditioning`] naming `vae_tiling` instead of
    /// silently rendering untiled, and otherwise forwards to
    /// [`SdPipeline::generate_with_progress`] (or [`SdPipeline::generate`]
    /// when no callback is supplied). Backends that tile override this;
    /// `progress` stays optional because a backend may have a cancel path
    /// without a combined cancel+progress vendor entrypoint.
    fn generate_with_tiling(
        &self,
        req: &Txt2ImgRequest,
        tiling: VaeTiling,
        cancel: &AtomicBool,
        progress: Option<&(dyn Fn(u32, u32) + Sync)>,
    ) -> Result<GeneratedImage, SdError> {
        if tiling != VaeTiling::vendor_default() {
            return Err(SdError::UnsupportedConditioning {
                field: "vae_tiling".to_owned(),
            });
        }
        match progress {
            Some(progress) => self.generate_with_progress(req, cancel, progress),
            None => self.generate(req, cancel),
        }
    }
    /// Backend tag recorded in bundle sidecars (`"stub"` here).
    fn backend_id(&self) -> &'static str;
    /// Kernel actually executed by this backend, for additive bundle
    /// provenance. `None` = the backend exposes no stable kernel id; the
    /// requested sampler name stays in the `sampler` sidecar field.
    fn executed_kernel(&self) -> Option<&'static str> {
        None
    }
    /// Kernel actually executed for `req`, for additive per-request
    /// provenance. Defaults to [`SdPipeline::executed_kernel`], so backends
    /// without a request-aware plan need no change; a dispatching backend
    /// overrides this to name the kernel it selected for this request.
    fn executed_kernel_for(&self, req: &Txt2ImgRequest) -> Option<&'static str> {
        let _ = req;
        self.executed_kernel()
    }
}

/// Deterministic stub: pixels are a pure function of the seed
/// (SAME seed = byte-identical PNG); honors `width`/`height`. The cancel
/// flag is honored per row (and before any work), answering
/// [`SdError::Cancelled`]. Recipe overrides
/// (`sampler`/`scheduler`/`cfg_scale`/`negative_prompt`), the
/// hires-fix pass, and the image inputs
/// (`loras`/`init_image`/`mask_image`/`strength`/`control_net`/
/// `control_image`/`controlnet_strength`/`control_type`) are REFUSED
/// (`UnsupportedConditioning`): the stub has no sampler, no img2img branch,
/// and no `ControlNet` — they only affect the real `SdCppPipeline` backend.
/// Callers that need control inputs applied must check the backend (the HTTP
/// surface answers `controlnet_unsupported` instead of rendering
/// uncontrolled).
/// Split-component files (`vae`/`clip`) are REFUSED, not ignored: a stub
/// render cannot apply them, and a silent ignore would misrepresent the
/// output — [`SdError::UnsupportedConditioning`] names the field.
#[derive(Debug, Default, Clone, Copy)]
pub struct StubPipeline;

impl SdPipeline for StubPipeline {
    fn backend_id(&self) -> &'static str {
        "stub"
    }

    fn generate(
        &self,
        req: &Txt2ImgRequest,
        cancel: &AtomicBool,
    ) -> Result<GeneratedImage, SdError> {
        let edge = req.width.max(req.height);
        if edge > MAX_EDGE {
            return Err(SdError::TooLarge { edge });
        }
        check_dimensions(req.width, req.height)?;
        if cancel.load(Ordering::Acquire) {
            return Err(SdError::Cancelled);
        }
        // The stub cannot apply this conditioning, so it refuses rather
        // than silently rendering without what the request asked for.
        let unsupported = [
            ("vae", req.vae.is_some()),
            ("clip", req.clip.is_some()),
            ("loras", req.loras.is_some()),
            ("init_image", req.init_image.is_some()),
            ("mask_image", req.mask_image.is_some()),
            ("hires_fix", req.hires.is_some()),
            ("control_net", req.control_net.is_some()),
            ("control_image", req.control_image.is_some()),
        ];
        if let Some((field, _)) = unsupported.into_iter().find(|(_, present)| *present) {
            return Err(SdError::UnsupportedConditioning {
                field: field.to_owned(),
            });
        }
        let mut rgba = vec![0u8; req.width as usize * req.height as usize * 4];
        let row_len = req.width as usize * 4;
        let mut px_index = 0usize;
        for (row, pixels) in rgba.chunks_mut(row_len).enumerate() {
            // Cooperative stop between rows: a cancel that arrived while
            // this "generation" was parked answers Cancelled mid-flight.
            if row > 0 && cancel.load(Ordering::Acquire) {
                return Err(SdError::Cancelled);
            }
            for px in pixels.as_chunks_mut::<4>().0 {
                let h = splitmix64(req.seed ^ px_index as u64).to_le_bytes();
                px[0] = h[7];
                px[1] = h[6];
                px[2] = h[5];
                px[3] = 255;
                px_index += 1;
            }
        }
        Ok(GeneratedImage {
            width: req.width,
            height: req.height,
            rgba,
        })
    }
}

/// Backend tag when compiled with `vulkan` (Vulkan execution on the dGPU).
#[cfg(feature = "vulkan")]
pub const SD_CPP_BACKEND_ID: &str = "sd-cpp-vulkan";
/// Backend tag for a CPU-only build (no `vulkan` feature).
#[cfg(not(feature = "vulkan"))]
pub const SD_CPP_BACKEND_ID: &str = "sd-cpp-cpu";

/// Vendored engine identity for the sd-cpp backends: the exact revs
/// `vendor.manifest.toml` pins (that manifest is the source of truth —
/// keep this in sync when a rev moves). Bundles record it as
/// `engine_version` (TASK-determinism-contract) so a run names the engine
/// that produced it.
pub const SD_CPP_ENGINE_VERSION: &str = "stable-diffusion.cpp 5dcfa79801213f23e27b3e83617350ebb8ea93aa (ggml eeda9ec48fc84a3df0bb9dcc19ae9053075a2539, diffusion-rs 89dcf933f754a173c31b2db30ca3df14ec899dac)";

/// The vendored engine identity for a backend id: `Some` for the sd-cpp
/// backends ([`SD_CPP_BACKEND_ID`]), `None` for everything else — the
/// stub is in-process honkbox code (covered by the bundle's recorded
/// `code_version`) and has no separate engine to name; `None` is honest
/// absence, never a fabricated version.
#[must_use]
pub fn engine_version_for(backend_id: &str) -> Option<&'static str> {
    (backend_id == SD_CPP_BACKEND_ID).then_some(SD_CPP_ENGINE_VERSION)
}

/// Real txt2img via `diffusion-rs` (stable-diffusion.cpp) on a caller-provided
/// single-file checkpoint (e.g. an SDXL finetune `.safetensors`).
///
/// Recipe: euler sampler, discrete (`normal`) scheduler, CFG 7.0 by default;
/// a [`Txt2ImgRequest`] may override sampler/scheduler/CFG/negative prompt
/// per request and run an optional hires-fix second pass ([`HiresFix`]). VAE tiling is an explicit policy ([`VaeTiling`]; default: on, vendor 32x32 px tile, 0.5 overlap — required because the 1024² fp16 VAE decode otherwise exceeds the per-allocation limit). `gen_img` writes one PNG to a
/// temp path; this impl reads it back and decodes to RGBA so the seam stays
/// container-free. `Send + Sync` holds: all `gen_img` state is function-local.
#[derive(Debug, Clone)]
pub struct SdCppPipeline {
    /// Absolute path to the checkpoint file (resolved by `server` via `registry`).
    model_path: PathBuf,
}

impl SdCppPipeline {
    /// Point the pipeline at a checkpoint file; nothing loads until `generate`.
    pub fn new(model_path: PathBuf) -> Self {
        Self { model_path }
    }
}

/// Tensor-name prefix sd.cpp version-detect needs on the `.model()` slot.
const DIFFUSION_PREFIX: &str = "model.diffusion_model.";

/// Largest safetensors header we sniff (a GGUF magic decodes as a giant len).
const HEADER_CAP: u64 = 64 * 1024 * 1024;

/// Pure sniff over a checkpoint's leading bytes: true when the safetensors
/// header parses and NONE of its tensor names carry [`DIFFUSION_PREFIX`]
/// (split-arch diffusion-only files, e.g. qwen-2.1-convrot). Garbage,
/// truncated, prefixed, or non-safetensors (GGUF) bytes all give false.
fn safetensors_header_is_prefixless(header: &[u8]) -> bool {
    let Some(len_bytes) = header.get(..8) else {
        return false;
    };
    let Ok(len_bytes): Result<[u8; 8], _> = len_bytes.try_into() else {
        return false;
    };
    // `end` saturates, so a GGUF-magic "len" can never match a real slice.
    let len = u64::from_le_bytes(len_bytes);
    let end = usize::try_from(len).map_or(usize::MAX, |l| 8usize.saturating_add(l));
    let Some(body) = header.get(8..end) else {
        return false;
    };
    let Ok(tensors) = serde_json::from_slice::<serde_json::Map<String, serde_json::Value>>(body)
    else {
        return false;
    };
    let mut any_tensor = false;
    for key in tensors.keys() {
        if key == "__metadata__" {
            continue;
        }
        any_tensor = true;
        if key.starts_with(DIFFUSION_PREFIX) {
            return false;
        }
    }
    any_tensor
}

/// True when `path` is a prefixless split safetensors file (see above);
/// reads only the 8 B length plus the header JSON. Unreadable, over-cap
/// (GGUF), or truncated files give false (`.model()` fallback).
fn checkpoint_needs_diffusion_slot(path: &std::path::Path) -> bool {
    use std::io::Read as _;
    let Ok(mut file) = std::fs::File::open(path) else {
        return false;
    };
    let mut len_bytes = [0u8; 8];
    if file.read_exact(&mut len_bytes).is_err() {
        return false;
    }
    let len = u64::from_le_bytes(len_bytes);
    if len == 0 || len > HEADER_CAP {
        return false;
    }
    let Ok(len) = usize::try_from(len) else {
        return false;
    };
    let mut header = vec![0u8; 8 + len];
    header[..8].copy_from_slice(&len_bytes);
    if file.read_exact(&mut header[8..]).is_err() {
        return false;
    }
    safetensors_header_is_prefixless(&header)
}

/// Map a [`Sampler`] onto the vendor `SampleMethod` C enum (variants and
/// order mirror [`SAMPLER_NAMES`] / the sd.cpp headers; exhaustiveness is
/// compile-checked by the match).
fn sampler_vendor(sampler: Sampler) -> diffusion_rs::api::SampleMethod {
    use diffusion_rs::api::SampleMethod as V;
    match sampler {
        Sampler::Euler => V::EULER_SAMPLE_METHOD,
        Sampler::EulerA => V::EULER_A_SAMPLE_METHOD,
        Sampler::Heun => V::HEUN_SAMPLE_METHOD,
        Sampler::Dpm2 => V::DPM2_SAMPLE_METHOD,
        Sampler::Dpmpp2sA => V::DPMPP2S_A_SAMPLE_METHOD,
        Sampler::Dpmpp2m => V::DPMPP2M_SAMPLE_METHOD,
        Sampler::Dpmpp2mV2 => V::DPMPP2Mv2_SAMPLE_METHOD,
        Sampler::Ipndm => V::IPNDM_SAMPLE_METHOD,
        Sampler::IpndmV => V::IPNDM_V_SAMPLE_METHOD,
        Sampler::Lcm => V::LCM_SAMPLE_METHOD,
        Sampler::DdimTrailing => V::DDIM_TRAILING_SAMPLE_METHOD,
        Sampler::Tcd => V::TCD_SAMPLE_METHOD,
        Sampler::ResMultistep => V::RES_MULTISTEP_SAMPLE_METHOD,
        Sampler::Res2s => V::RES_2S_SAMPLE_METHOD,
        Sampler::ErSde => V::ER_SDE_SAMPLE_METHOD,
        Sampler::EulerCfgPp => V::EULER_CFG_PP_SAMPLE_METHOD,
        Sampler::EulerACfgPp => V::EULER_A_CFG_PP_SAMPLE_METHOD,
        Sampler::EulerGe => V::EULER_GE_SAMPLE_METHOD,
        Sampler::Dpmpp2mSde => V::DPMPP2M_SDE_SAMPLE_METHOD,
        Sampler::Dpmpp2mSdeBt => V::DPMPP2M_SDE_BT_SAMPLE_METHOD,
        Sampler::Lms => V::LMS_SAMPLE_METHOD,
    }
}

/// Map a [`Scheduler`] onto the vendor `Scheduler` C enum.
fn scheduler_vendor(scheduler: Scheduler) -> diffusion_rs::api::Scheduler {
    use diffusion_rs::api::Scheduler as V;
    match scheduler {
        Scheduler::Discrete => V::DISCRETE_SCHEDULER,
        Scheduler::Karras => V::KARRAS_SCHEDULER,
        Scheduler::Exponential => V::EXPONENTIAL_SCHEDULER,
        Scheduler::Ays => V::AYS_SCHEDULER,
        Scheduler::Gits => V::GITS_SCHEDULER,
        Scheduler::SgmUniform => V::SGM_UNIFORM_SCHEDULER,
        Scheduler::Simple => V::SIMPLE_SCHEDULER,
        Scheduler::Smoothstep => V::SMOOTHSTEP_SCHEDULER,
        Scheduler::KlOptimal => V::KL_OPTIMAL_SCHEDULER,
        Scheduler::Lcm => V::LCM_SCHEDULER,
        Scheduler::BongTangent => V::BONG_TANGENT_SCHEDULER,
        Scheduler::Ltx2 => V::LTX2_SCHEDULER,
        Scheduler::LogitNormal => V::LOGIT_NORMAL_SCHEDULER,
        Scheduler::Flux2 => V::FLUX2_SCHEDULER,
        Scheduler::Flux => V::FLUX_SCHEDULER,
        Scheduler::Beta => V::BETA_SCHEDULER,
        Scheduler::LladaImage => V::LLADA_IMAGE_SCHEDULER,
    }
}

/// `ControlNet` inputs from [`Txt2ImgRequest`]: `Some((weights, image))` when
/// both halves are present, `None` = plain generation. A lone half is an
/// error: the engine ignores a control image when no `ControlNet` is loaded
/// (the weights without one condition nothing), so rendering without the
/// requested conditioning would misrepresent the output.
fn control_pair(req: &Txt2ImgRequest) -> Result<Option<(&std::path::Path, &[u8])>, SdError> {
    match (req.control_net.as_deref(), req.control_image.as_deref()) {
        (Some(weights), Some(png)) => Ok(Some((weights, png))),
        (None, None) => Ok(None),
        (Some(_), None) => Err(SdError::Backend(
            "control_net weights without control_image: nothing to condition on".to_owned(),
        )),
        (None, Some(_)) => Err(SdError::Backend(
            "control_image without control_net weights: the engine ignores a control image when no ControlNet is loaded".to_owned(),
        )),
    }
}

/// Stage `ControlNet` for a generation: resolve the pair
/// ([`control_pair`]), write the conditioning PNG to a unique temp file
/// (the vendor reads every image input from a path), point the generation
/// config at that path and the model config at the weights (they load with
/// the sd context). Returns the temp path for post-run cleanup; `None` =
/// plain generation.
fn stage_control(
    req: &Txt2ImgRequest,
    config: &mut diffusion_rs::api::ConfigBuilder,
    model: &mut diffusion_rs::api::ModelConfigBuilder,
) -> Result<Option<PathBuf>, SdError> {
    let Some((weights, png)) = control_pair(req)? else {
        return Ok(None);
    };
    // Loud, early refusal: the engine logs-and-moves-on when ControlNet
    // weights fail to load and would render the prompt unconditioned, so a
    // weights path that does not resolve to a readable file is an error
    // here, never an unconditioned render.
    if !weights.exists() {
        return Err(SdError::Backend(format!(
            "control_net weights not found: {}",
            weights.display()
        )));
    }
    let path = honkbox_residency::bucket_dir("sd-control")
        .map_err(|e| SdError::Backend(e.to_string()))?
        .join(format!(
            "control-{}-{}-{}.png",
            std::process::id(),
            req.seed,
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos()),
        ));
    std::fs::write(&path, png).map_err(|e| SdError::Backend(e.to_string()))?;
    model.control_net(weights.to_path_buf());
    config.control_image(path.clone());
    // The named conditioning type rides into the engine (a union ControlNet
    // refuses to run without one); `None` stays the vendor default `none` —
    // the preprocessed-map behavior, byte-identical to before typed
    // execution landed.
    config.control_type(
        req.control_type
            .unwrap_or(sd_control_type_t::SD_CONTROL_TYPE_NONE),
    );
    Ok(Some(path))
}

/// Build the vendor hires-fix bundle for `req`: the latent-interpolation
/// upscaler, or the model-backed ESRGAN upscaler when
/// [`HiresFix::upscaler_model`] names a weight file, plus target size
/// (explicit target, else base * scale rounded) and second-pass denoise.
/// `None` = single-pass generation. A modeled upscaler whose file does not
/// exist is a loud refusal here: the vendor `hires_params` PANICS on
/// `SD_HIRES_UPSCALER_MODEL` with no custom model path, so this check must
/// never let that combination through.
fn hires_vendor_params(
    req: &Txt2ImgRequest,
) -> Result<
    Option<(
        diffusion_rs::api::Upscaler,
        diffusion_rs::api::HiresParams,
        Option<PathBuf>,
    )>,
    SdError,
> {
    let Some(hires) = &req.hires else {
        return Ok(None);
    };
    if let Some(path) = &hires.upscaler_model
        && !path.exists()
    {
        return Err(SdError::Backend(format!(
            "upscaler model not found: {}",
            path.display()
        )));
    }
    let (target_width, target_height) = hires_target((req.width, req.height), hires);
    let params = diffusion_rs::api::HiresParamsBuilder::default()
        .width(target_width.cast_signed())
        .height(target_height.cast_signed())
        .denoising_strength(hires.denoising_strength)
        .build()
        .map_err(|e| SdError::Backend(e.to_string()))?;
    Ok(Some(match &hires.upscaler_model {
        Some(path) => (
            diffusion_rs::api::Upscaler::SD_HIRES_UPSCALER_MODEL,
            params,
            Some(path.clone()),
        ),
        None => (
            diffusion_rs::api::Upscaler::SD_HIRES_UPSCALER_LATENT,
            params,
            None,
        ),
    }))
}

/// Per-request model-config wiring for [`SdCppPipeline::generate`]: the
/// scheduler recipe (vendor design keeps it on the model config), split
/// encoder/VAE files (`--clip` feeds the llm (Qwen-VL-class) slot, `--vae`
/// the standalone VAE), per-request `LoRA` adapters (the vendor maps file
/// STEMS inside one directory to (path, multiplier) pairs, so `server`
/// resolves catalog slugs to same-dir absolute paths and we re-derive the
/// parts here; high-noise split stays fixed off, not exposed on the API),
/// and the vendor-native hires-fix second pass (the latent is interpolated
/// up to the target after the base pass, then re-denoised at
/// `denoising_strength`; the interpolation-only upscaler needs no extra
/// weights, while a modeled upscaler carries its ESRGAN weight file).
fn wire_model(req: &Txt2ImgRequest, model: &mut ModelConfigBuilder) -> Result<(), SdError> {
    model.scheduler(match req.scheduler {
        Some(scheduler) => scheduler_vendor(scheduler),
        None => VendorScheduler::DISCRETE_SCHEDULER,
    });
    if let Some(clip) = req.clip.clone() {
        model.llm(clip);
    }
    if let Some(vae) = req.vae.clone() {
        model.vae(vae);
    }
    if let Some(loras) = &req.loras {
        let first = loras
            .first()
            .ok_or_else(|| SdError::Backend("empty lora list".to_owned()))?;
        let dir = first
            .path
            .parent()
            .ok_or_else(|| SdError::Backend("lora path has no parent directory".to_owned()))?;
        let specs = loras
            .iter()
            .map(|lora| LoraSpec {
                file_name: lora
                    .path
                    .file_stem()
                    .and_then(|stem| stem.to_str())
                    .unwrap_or_default()
                    .to_owned(),
                is_high_noise: false,
                multiplier: lora.strength,
            })
            .collect();
        model.lora_models(dir, specs);
    }
    if let Some((upscaler, params, custom_model)) = hires_vendor_params(req)? {
        model.hires_params(upscaler, params, custom_model.as_deref());
    }
    Ok(())
}

/// Read the rendered PNG and remove every temp output, even when generation
/// failed. Called unconditionally before the generation error is applied.
fn read_and_remove_outputs(
    out: &std::path::Path,
    control: Option<&std::path::Path>,
) -> Option<Vec<u8>> {
    let bytes = std::fs::read(out).ok();
    let _ = std::fs::remove_file(out);
    if let Some(path) = control {
        let _ = std::fs::remove_file(path);
    }
    bytes
}

impl SdPipeline for SdCppPipeline {
    fn backend_id(&self) -> &'static str {
        SD_CPP_BACKEND_ID
    }

    fn generate(
        &self,
        req: &Txt2ImgRequest,
        cancel: &AtomicBool,
    ) -> Result<GeneratedImage, SdError> {
        self.render(req, VaeTiling::vendor_default(), cancel, None)
    }

    fn generate_with_progress(
        &self,
        req: &Txt2ImgRequest,
        cancel: &AtomicBool,
        progress: &(dyn Fn(u32, u32) + Sync),
    ) -> Result<GeneratedImage, SdError> {
        // Real per-step progress: the vendor callback is installed by
        // `gen_img_with_progress` (see `render`).
        self.render(req, VaeTiling::vendor_default(), cancel, Some(progress))
    }

    fn generate_with_tiling(
        &self,
        req: &Txt2ImgRequest,
        tiling: VaeTiling,
        cancel: &AtomicBool,
        progress: Option<&(dyn Fn(u32, u32) + Sync)>,
    ) -> Result<GeneratedImage, SdError> {
        self.render(req, tiling, cancel, progress)
    }
}

impl SdCppPipeline {
    /// Shared generation body: `tiling` is the effective VAE policy applied
    /// to the encode/decode, and `progress` (when given) receives the vendor's
    /// per-step `(step, total)` ticks.
    fn render(
        &self,
        req: &Txt2ImgRequest,
        tiling: VaeTiling,
        cancel: &AtomicBool,
        progress: Option<&(dyn Fn(u32, u32) + Sync)>,
    ) -> Result<GeneratedImage, SdError> {
        #[cfg(feature = "vulkan")]
        use diffusion_rs::api::{BackendDevice, Module};

        let edge = req.width.max(req.height);
        if edge > MAX_EDGE {
            return Err(SdError::TooLarge { edge });
        }
        check_dimensions(req.width, req.height)?;
        // Reject an invalid tiling policy before any model work: the engine
        // would silently clamp or raise the values instead.
        tiling.validate()?;
        // A cancel that arrived while this request waited (admission queue,
        // prior batch images) cancels without touching the model at all.
        if cancel.load(Ordering::Acquire) {
            return Err(SdError::Cancelled);
        }
        // Unique temp PNG: pid + nanos, so concurrent generates never collide.
        let out = honkbox_residency::bucket_dir("sd-decode")
            .map_err(|e| SdError::Backend(e.to_string()))?
            .join(format!(
                "decode-{}-{}-{}.png",
                std::process::id(),
                req.seed,
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |d| d.as_nanos()),
            ));
        let mut config = ConfigBuilder::default();
        config
            .prompt(req.prompt.clone())
            .negative_prompt(req.negative_prompt.clone().unwrap_or_default())
            // Recipe defaults (euler, CFG 7.0) match the pre-passthrough
            // fixed slice exactly; `None` fields are byte-identical behavior.
            .cfg_scale(req.cfg_scale.unwrap_or(7.0))
            .seed(req.seed.cast_signed())
            .steps(req.steps.cast_signed())
            .width(req.width.cast_signed())
            .height(req.height.cast_signed())
            .sampling_method(match req.sampler {
                Some(sampler) => sampler_vendor(sampler),
                None => SampleMethod::EULER_SAMPLE_METHOD,
            })
            // img2img/inpaint: the vendor reads both images from paths
            // (empty path = txt2img) and takes the denoise strength here;
            // the None values are byte-identical to the vendor defaults.
            .init_img(req.init_image.clone().unwrap_or_default())
            .mask_img(req.mask_image.clone().unwrap_or_default())
            .strength(req.strength.unwrap_or(IMG2IMG_STRENGTH))
            // ControlNet guidance; only consumed when a control image is
            // set (the pair check in [`stage_control`] rejects a lone
            // half), and the None branch is byte-identical to the vendor
            // default (0.9).
            .control_strength(req.controlnet_strength.unwrap_or(CONTROLNET_STRENGTH))
            .output(out.clone());
        let mut model = ModelConfigBuilder::default();
        // ControlNet conditioning: temp PNG + named control type via
        // [`stage_control`]; an unnamed type stays the vendor default (NONE,
        // preprocessed image).
        let control_path = stage_control(req, &mut config, &mut model)?;
        let config = config
            .build()
            .map_err(|e| SdError::Backend(e.to_string()))?;
        // VAE tiling: 1024² fp16 decode needs a ~4.8 GB contiguous Vulkan buffer,
        // over the per-allocation limit (OOM evidence 2026-11-15, 7900 XTX).
        // Sampling stays full-frame; only the VAE decode is tiled.
        // Prefixless split checkpoints (qwen-2.1-convrot) miss version-detect
        // through `.model()`; their loader only prepends the missing prefix on
        // the `.diffusion_model()` slot. GGUF/unreadable files take `.model()`.
        if checkpoint_needs_diffusion_slot(&self.model_path) {
            model.diffusion_model(self.model_path.clone());
        } else {
            model.model(self.model_path.clone());
        }
        // Tile-unit resolution at the pinned rev: the Rust builder default
        // is (32, 32) (`vendor/diffusion-rs/src/api.rs` model config), copied
        // verbatim into `sd_tiling_params_t.tile_size_w/h`. The C side reads
        // those as IMAGE pixels: 0 falls back to 256
        // (`include/stable-diffusion.h`), then `get_tile_sizes` divides by the
        // VAE scale factor (8 for the SD family) to get latent tile
        // dimensions (`src/model/vae/vae.hpp`). So the historical
        // `vae_tiling(true)`-only call decoded 32x32-image-pixel tiles (4x4
        // latent), not the 256 px the C zero-default suggests; and the engine
        // clamps `target_overlap` to [0, 0.5] (same file), which is why the
        // policy validates that range.
        model
            .n_threads(0)
            .vae_tiling(tiling.enabled)
            .vae_tile_size((tiling.tile.0.cast_signed(), tiling.tile.1.cast_signed()))
            .vae_tile_overlap(tiling.overlap);
        // Per-request wiring: scheduler recipe, split files, LoRAs, hires.
        wire_model(req, &mut model)?;
        #[cfg(feature = "vulkan")]
        model.backend(std::collections::HashMap::from([(
            Module::Model,
            vec![BackendDevice::VULKAN0],
        )]));
        let mut model_config = model.build().map_err(|e| SdError::Backend(e.to_string()))?;
        // Engine-level cancellation (TASK-sd-ffi-cancel): `gen_img_with_cancel`
        // polls a vendor `CancelHandle`; a scoped relay thread flips it as
        // soon as the caller's shared flag sets. The vendor side relays the
        // handle into `sd_cancel_generation` (`stable-diffusion.h:611`),
        // which the engine polls between sampling steps; a hard stop makes
        // `generate_image` return without an image and surfaces here as
        // [`SdError::Cancelled`]. The relay stops with the scope (worst
        // case one 25 ms poll after the FFI call returns).
        let gen_result = run_generation(&config, &mut model_config, cancel, progress);
        let rendered = gen_result.map_err(|err| match err {
            diffusion_rs::api::DiffusionError::Cancelled => SdError::Cancelled,
            other => SdError::Backend(other.to_string()),
        });
        let bytes = read_and_remove_outputs(&out, control_path.as_deref());
        rendered?;
        let bytes = bytes.ok_or_else(|| {
            SdError::Backend(format!("generated image missing at {}", out.display()))
        })?;
        let img = image::load_from_memory(&bytes)
            .map_err(|e| SdError::Encode(e.to_string()))?
            .to_rgba8();
        Ok(GeneratedImage {
            width: img.width(),
            height: img.height(),
            rgba: img.into_raw(),
        })
    }
}

/// Run one generation, opting into the vendor entrypoint that matches the
/// requested observation.
///
/// The pinned vendor exposes cancel and progress in SEPARATE entrypoints:
/// `gen_img_with_progress` installs the step callback but takes no
/// `CancelHandle`, while `gen_img_with_cancel` passes no progress sender
/// (vendor api.rs:1498-1504, 1594-1600; the private combined
/// `gen_img_maybe_progress` already accepts both). Until a vendor patch
/// exposes the combination, a progress-observable render cannot also be
/// cancelled mid-call and a cancellable render reports no ticks; the route
/// still checks its cancel token before and between images. Progress wins
/// when both are available because a job id always exists and a silent
/// multi-minute render is the failure that path fixes.
fn run_generation(
    config: &diffusion_rs::api::Config,
    model_config: &mut diffusion_rs::api::ModelConfig,
    cancel: &AtomicBool,
    progress: Option<&(dyn Fn(u32, u32) + Sync)>,
) -> Result<(), diffusion_rs::api::DiffusionError> {
    match progress {
        Some(progress) => {
            let (tx, rx) = std::sync::mpsc::channel::<diffusion_rs::api::Progress>();
            std::thread::scope(|scope| {
                let forward = scope.spawn(move || {
                    for tick in rx {
                        progress(
                            u32::try_from(tick.step).unwrap_or(0),
                            u32::try_from(tick.steps).unwrap_or(0),
                        );
                    }
                });
                let rendered = diffusion_rs::api::gen_img_with_progress(config, model_config, tx);
                // The vendor drops its sender when the call returns, so the
                // forwarder drains the last ticks and exits.
                let _ = forward.join();
                rendered
            })
        }
        None => std::thread::scope(|scope| {
            let stop = Arc::new(AtomicBool::new(false));
            let handle = diffusion_rs::api::CancelHandle::new();
            let relay = scope.spawn({
                let handle = handle.clone();
                let stop = Arc::clone(&stop);
                move || {
                    while !stop.load(Ordering::Relaxed) {
                        if cancel.load(Ordering::Acquire) {
                            handle.cancel();
                            return;
                        }
                        std::thread::sleep(Duration::from_millis(25));
                    }
                }
            });
            let rendered = diffusion_rs::api::gen_img_with_cancel(config, model_config, &handle);
            stop.store(true, Ordering::Relaxed);
            let _ = relay.join();
            rendered
        }),
    }
}

/// Output container for [`encode_image`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputFormat {
    /// Lossless PNG (default; deterministic bytes for a fixed seed).
    Png,
    /// Lossy JPEG, quality 90.
    Jpeg,
    /// Lossless WebP (`image` 0.25 has no lossy knob).
    Webp,
}

impl OutputFormat {
    /// File extension for bundle art (`jpg`, not `jpeg`).
    pub fn extension(self) -> &'static str {
        match self {
            OutputFormat::Png => "png",
            OutputFormat::Jpeg => "jpg",
            OutputFormat::Webp => "webp",
        }
    }

    /// Full lowercase name recorded in bundle sidecars (`jpeg`, not `jpg`).
    pub fn name(self) -> &'static str {
        match self {
            OutputFormat::Png => "png",
            OutputFormat::Jpeg => "jpeg",
            OutputFormat::Webp => "webp",
        }
    }

    /// IANA media type for the encoded bytes (HTTP responses).
    pub fn mime(self) -> &'static str {
        match self {
            OutputFormat::Png => "image/png",
            OutputFormat::Jpeg => "image/jpeg",
            OutputFormat::Webp => "image/webp",
        }
    }

    /// Parse a wire format name (the `name()` spelling); `None` = unknown.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "png" => Some(OutputFormat::Png),
            "jpeg" => Some(OutputFormat::Jpeg),
            "webp" => Some(OutputFormat::Webp),
            _ => None,
        }
    }

    /// Every encoder compiled into this crate (the authoritative source for
    /// capability advertisement — `GET /v1/capabilities` `formats.write`
    /// lists exactly these).
    pub const ALL: [OutputFormat; 3] = [OutputFormat::Png, OutputFormat::Jpeg, OutputFormat::Webp];

    /// `true` when `output_compression` affects this container: JPEG quality
    /// only (PNG is deterministic; the WebP encoder is lossless-only in
    /// `image` 0.25).
    #[must_use]
    pub const fn compression_applies(self) -> bool {
        matches!(self, OutputFormat::Jpeg)
    }
}

/// JPEG quality used when the caller does not override it.
pub const DEFAULT_JPEG_QUALITY: u8 = 90;

/// Encode an image in the requested container.
///
/// Takes ownership at the public boundary; the encoder borrows the pixel
/// buffer, so callers keep one canonical render result per invocation.
/// JPEG uses [`DEFAULT_JPEG_QUALITY`]; WebP is lossless-only in `image` 0.25
/// (no quality knob).
#[allow(clippy::needless_pass_by_value)] // stable public API: one render, one call
pub fn encode_image(img: GeneratedImage, format: OutputFormat) -> Result<Vec<u8>, SdError> {
    encode_image_with_quality(&img, format, DEFAULT_JPEG_QUALITY)
}

/// Requested final container bytes plus an optional lossless PNG master.
///
/// PNG and lossless WebP finals already preserve the worker's exact RGBA8
/// pixels, so `master_png` is `None`. Lossy JPEG finals produce a separate
/// lossless PNG master encoded from the same borrowed RGBA8 buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedImagePair {
    /// Requested final output container bytes.
    pub final_bytes: Vec<u8>,
    /// Lossless PNG master when `format` is lossy (`Some` for JPEG, `None` for PNG/WebP).
    pub master_png: Option<Vec<u8>>,
}

/// Encode a borrowed RGBA8 image into the requested container without cloning
/// or taking ownership of the RGBA8 buffer.
pub fn encode_image_ref(
    img: &GeneratedImage,
    format: OutputFormat,
    jpeg_quality: u8,
) -> Result<Vec<u8>, SdError> {
    profile_encode::encode_image_ref_with_profile(img, format, jpeg_quality, None)
}

/// Encode the requested final and (for lossy JPEG) a lossless PNG master from
/// one borrowed [`GeneratedImage`] without cloning its RGBA8 buffer.
pub fn encode_image_with_master(
    img: &GeneratedImage,
    format: OutputFormat,
    jpeg_quality: u8,
) -> Result<EncodedImagePair, SdError> {
    profile_encode::encode_image_with_master_profile(img, format, jpeg_quality, None)
}

/// [`encode_image`] with an explicit JPEG quality (`0-100`; ignored for PNG
/// and the lossless WebP encoder).
pub fn encode_image_with_quality(
    img: &GeneratedImage,
    format: OutputFormat,
    jpeg_quality: u8,
) -> Result<Vec<u8>, SdError> {
    encode_image_ref(img, format, jpeg_quality)
}

/// `splitmix64`: cheap per-pixel hash, no tables, no deps.
///
/// Public so the direct-Vulkan backend can derive seeded latent noise from the
/// same hash instead of keeping a second copy.
pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

mod profile_encode;

pub use profile_encode::{encode_image_ref_with_profile, encode_image_with_master_profile};

#[cfg(test)]
#[path = "tests.rs"]
mod tests;

/// Native video generation seam (TASK-video-ffi-spike); see [video].
pub mod video;

/// Deterministic CPU frame interpolation (FEAT-video-i2v-frames).
pub mod video_cpu;

/// Video-upscale entry seam (TASK-upscale-video-entry); see [video_upscale].
pub mod video_upscale;

/// Per-module placement grammar (`te=`/`vae=`/`diffusion=`/`all=`), its
/// single-device admission policy and the per-job placement record.
pub mod placement;
