//! DTOs split out of the crate root; re-exported there for a flat API.

use super::{Deserialize, Serialize, TS, ToSchema};
use crate::OpenAiErrorDetail;

/// `POST /v1/images/generations` request (REQ-10). `OpenAI` shape: `prompt`
/// required; `model` optional (server default SD pipeline); `size` is
/// `"WxH"` pixels (default `1024x1024`, longest edge capped by sd-core);
/// `n` defaults to 1 and is clamped (never rejected) to 4;
/// `response_format` currently only accepts `"b64_json"`.
/// A `batch` count requests that many seeded variants under ONE job/lease;
/// the count is bounded (1-16, named 400 outside) and every result lands in
/// one bundle with a bounded contact-sheet artifact. Failed variants are
/// named in the response's `batch_failures`.
///
/// Recipe overrides (all optional; omitting every one is byte-identical to
/// the pre-passthrough fixed recipe: euler sampler, `normal`/discrete
/// scheduler, CFG 7.0, server-chosen seed base):
/// - `sampler`: one of the sd.cpp sampler names; an unknown name is a 400
///   naming it (accepted list comes from sd-core `SAMPLER_NAMES`).
/// - `scheduler`: one of the sd.cpp scheduler names; unknown name = 400.
/// - `cfg_scale`: classifier-free guidance scale in `[1.0, 30.0]`; outside
///   the range is a 400 (rejected, never silently clamped).
/// - `negative_prompt`: text steered away from in CFG models.
/// - `seed`: RNG base; per-image seed = `seed + i`. Omitted = the
///   server-chosen fixed base (deterministic, like today).
/// - `loras`: per-request `LoRA` adapters (max 2; each `slug` resolves
///   against catalog entries of kind `lora` by slug or alias — unknown
///   names are a 400 naming the offender). `strength` is the adapter
///   multiplier, default 1.0, accepted range `[-2.0, 2.0]` (out of range
///   is a 400, never clamped). Weight licensing is the operator's
///   responsibility: honkbox never bundles `LoRA` weights, and the curated
///   catalog `license` is surfaced as a response warning when known — a
///   missing license means all-rights-reserved, i.e. local-only use
///   (ReviewedLicense-AGPL §2b/§2c). The high-noise adapter split is not
///   exposed; requests always apply adapters as standard `LoRA`s. Base-model
///   mismatch cannot be detected today (no base tags are recorded on scan
///   entries or `LoRA` files), so it is neither warned about nor rejected.
///
/// **Named recipes and precedence**: `recipe` selects a curated bundle
/// (sampler/scheduler/cfg/steps for a checkpoint family; names come from
/// sd-core's supported enums and mirror the vendored stable-diffusion.cpp
/// presets — e.g. `sd15`, `sdxl`, `sd35`, `turbo`, `lcm`, `flux-dev`,
/// `flux-schnell`; an unknown name is a 400 listing every accepted value).
/// Explicit per-field overrides ALWAYS win over the recipe defaults, which
/// in turn win over the server defaults: request field > recipe > server
/// default. Omitting `recipe` and every override field reproduces the
/// pre-recipe fixed recipe exactly (euler, discrete, CFG 7.0, 20 steps).
/// The applied recipe name — and which fields a recipe actually supplied —
/// land verbatim in the job bundle sidecar.
#[derive(Debug, Clone, Serialize, Deserialize, TS, ToSchema)]
pub struct ImagesGenerationRequest {
    /// Model id (alias or registry slug) from the SD catalog; omitted →
    /// the startup-configured SD pipeline (`--sd-model`, stub default).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Text prompt (required).
    pub prompt: String,
    /// Image size as `"WxH"` pixels (e.g. `"1024x1024"`); default
    /// `1024x1024`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<String>,
    /// Number of images (1-4; above 4 is clamped down with a warn, never a
    /// 400 — the same clamp-not-reject policy as `ttl_seconds`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n: Option<u32>,
    /// Bounded batch size (1-16): render this many seeded variants under one
    /// job and GPU lease, in one bundle with a contact-sheet artifact.
    /// Out-of-range values and an explicit `n` alongside `batch` are named
    /// 400s (never clamped). Omitted = the ordinary single-request `n` path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch: Option<u32>,
    /// Ordered grid-sweep axes (`TASK-grid-sweep-axes`): Cartesian product of
    /// closed parameter axes (`sampler`, `steps`, `cfg`, `seed`, `model`,
    /// `preset`, `prompt`), bounded to at most 16 total cells. Cannot be
    /// combined with `batch` or `n`; unknown axes, non-finite numbers, empty
    /// value lists, duplicate axes, and oversized sweeps are rejected with a
    /// 400 before admission.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid_axes: Option<Vec<GridSweepAxis>>,
    /// Output encoding; only `"b64_json"` is supported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<String>,
    /// Output container for the returned image bytes: `"png"` (default),
    /// `"jpeg"`, or `"webp"` (lossless). Unknown names are rejected with a
    /// 400 listing the accepted values. The `response_format` transport
    /// encoding stays `"b64_json"` either way.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_format: Option<String>,
    /// JPEG quality in `[0, 100]` (the `OpenAI` `output_compression`
    /// precedent). Only meaningful with `output_format: "jpeg"` — PNG is
    /// lossless and WebP is encoded lossless-only today, so the value is
    /// documented-and-ignored there. Non-integer or out-of-range values are
    /// rejected with a 400 (`invalid_output_compression`), never clamped.
    /// Omitted = JPEG quality 90.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_compression: Option<serde_json::Value>,
    /// Sampler override (sd.cpp name, e.g. `"euler"`, `"dpm++2m"`);
    /// unknown names are rejected with a 400 listing the accepted values.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampler: Option<String>,
    /// Scheduler override (sd.cpp name, e.g. `"discrete"`, `"karras"`);
    /// unknown names are rejected with a 400 listing the accepted values.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scheduler: Option<String>,
    /// Classifier-free guidance scale; accepted range `[1.0, 30.0]`, values
    /// outside it are rejected with a 400 (never silently clamped).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cfg_scale: Option<f32>,
    /// Negative prompt (empty/omitted = none).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub negative_prompt: Option<String>,
    /// RNG seed base; per-image seed = `seed + i`. Omitted = the fixed
    /// server-chosen base (deterministic across identical requests).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Per-request `LoRA` adapters (see the struct-level docs for the
    /// licensing and validation rules); omit = plain checkpoint render.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loras: Option<Vec<ImagesLora>>,
    /// Named generation recipe (curated sampler/scheduler/cfg/steps bundle
    /// per checkpoint family); unknown names are rejected with a 400 listing
    /// every accepted value. Explicit per-field overrides win over recipe
    /// defaults (see the struct-level precedence docs).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recipe: Option<String>,
    /// Diffusion steps override; accepted range `[1, 100]`, outside it is a
    /// 400 (rejected, never clamped). Omitted = the recipe default, else the
    /// server default of 20.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steps: Option<u32>,
    /// Optional hires-fix second pass: generate at `size`, interpolate the
    /// latent up to the target, re-denoise (see [`ImagesHiresFix`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hires_fix: Option<ImagesHiresFix>,
    /// `ControlNet` slug or alias of a `controlnet`-kind catalog entry
    /// (honkbox extension, not part of the `OpenAI` image shape). Accepted
    /// and validated (unknown slug = 400) together with
    /// [`ImagesGenerationRequest::control_image`]; a fully valid pair is
    /// applied by the sd-cpp pipeline (weights load with the model
    /// context, the conditioning image steers the render). A pipeline that
    /// cannot apply control inputs (the stub backend) is answered with an
    /// explicit 501 (`controlnet_unsupported`), never silently ignored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub controlnet: Option<String>,
    /// Conditioning image for [`ImagesGenerationRequest::controlnet`]:
    /// base64-encoded PNG. Validated (bad base64 / not a PNG = 400) and
    /// applied as-is by the sd-cpp pipeline — pass a preprocessed
    /// conditioning map (depth, edges, pose); the engine resizes it to the
    /// generation size.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub control_image: Option<String>,
    /// `ControlNet` guidance strength in `(0, 1]` (how hard the conditioning
    /// image steers the render); values outside the range are rejected with
    /// a 400 (`invalid_controlnet_strength`), never clamped. Omitted = the
    /// vendor default 0.9 (stable-diffusion.cpp `--control-strength`).
    /// Only meaningful with `controlnet` + `control_image`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub controlnet_strength: Option<f32>,
    /// `ControlNet` conditioning type (honkbox extension): what the
    /// conditioning image depicts — one of the engine's names or aliases
    /// (`none`, `openpose`, `depth`, `scribble`, `canny`, `normal`,
    /// `segment`, `tile`, `repaint`, plus engine aliases like `lineart`,
    /// `hed`, `mlsd`). Validated against the engine's own name table
    /// (unknown names are a 400 `unknown_control_type`); a union
    /// `ControlNet` requires a named type while a classic one accepts the
    /// default `none` (omitted = `none`, the preprocessed-map behavior).
    /// Only meaningful with `controlnet` + `control_image`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub control_type: Option<String>,
    /// Optional standalone VAE slug (alias or catalog slug, resolved like
    /// the CLI `--vae` path: kind-agnostic, license-gated); passed into
    /// `Txt2ImgRequest.vae`. Omitted = the checkpoint's own VAE. Unknown
    /// slugs are a 404 naming the slug; backends that cannot apply a VAE
    /// override answer a named 501 (`vae_clip_unsupported`), never a silent
    /// ignore.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vae: Option<String>,
    /// Optional text-encoder slug (alias or catalog slug, resolved like the
    /// CLI `--clip` path: kind-agnostic, license-gated); passed into
    /// `Txt2ImgRequest.clip`. Omitted = the checkpoint's bundled
    /// encoders. Same 404/501 contract as `vae`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clip: Option<String>,
    /// Optional VAE tiling policy for the real sd.cpp backend (see
    /// [`ImagesVaeTiling`]); omitted = the backend default (tiling on,
    /// 32x32 px tile, 0.5 overlap). Invalid values are a 400
    /// (`invalid_vae_tiling`), never clamped; a non-default policy on a
    /// backend that cannot tile is a named 501, never a silent ignore.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vae_tiling: Option<ImagesVaeTiling>,
}

/// Closed parameter-axis vocabulary for grid sweeps (`TASK-grid-sweep-axes`).
/// Raw/unsafe axes such as `path`, `url`, `command`, `code`, or `raw_json` are
/// rejected at deserialization (400).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, TS, ToSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum GridAxisKind {
    /// Sampler name (sd.cpp name, e.g. `"euler"`, `"dpm++2m"`).
    Sampler,
    /// Diffusion step count in `[1, 100]`.
    Steps,
    /// Classifier-free guidance scale in `[1.0, 30.0]`.
    Cfg,
    /// Explicit RNG seed.
    Seed,
    /// SD catalog model slug or alias.
    Model,
    /// Operator prompt/style preset id resolved server-side per cell.
    Preset,
    /// Explicit prompt text override for the cell.
    Prompt,
}

impl GridAxisKind {
    /// Wire name of this axis.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Sampler => "sampler",
            Self::Steps => "steps",
            Self::Cfg => "cfg",
            Self::Seed => "seed",
            Self::Model => "model",
            Self::Preset => "preset",
            Self::Prompt => "prompt",
        }
    }
}

/// One typed value entry on a [`GridSweepAxis`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(untagged)]
pub enum GridAxisValue {
    /// Unsigned integer value (`steps` or `seed`; also accepted for `cfg`).
    Int(u64),
    /// Floating-point value (`cfg`).
    Float(f64),
    /// String value (`sampler`, `model`, `preset`, `prompt`).
    Text(String),
}

/// One ordered axis declaration in [`ImagesGenerationRequest::grid_axes`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct GridSweepAxis {
    /// Closed axis name (`sampler|steps|cfg|seed|model|preset|prompt`).
    pub axis: GridAxisKind,
    /// Ordered non-empty list of values to sweep along this axis.
    pub values: Vec<GridAxisValue>,
}

/// One per-request `LoRA` adapter on [`ImagesGenerationRequest::loras`].
#[derive(Debug, Clone, Serialize, Deserialize, TS, ToSchema)]
pub struct ImagesLora {
    /// Catalog slug or alias of a `lora`-kind entry (e.g.
    /// `comfy:loras/detail.safetensors`); unknown names are a 400.
    pub slug: String,
    /// Adapter multiplier; default 1.0, accepted range `[-2.0, 2.0]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strength: Option<f32>,
}

/// Optional hires-fix second pass on [`ImagesGenerationRequest::hires_fix`].
/// Vendor-native two-pass upscale (stable-diffusion.cpp `sd_hires_params_t`,
/// latent upscaler): the image is generated at the requested `size`, the
/// latent is interpolated up to the target, and a second pass re-denoises at
/// `denoise`. `target` wins over `scale`. The final edge stays under the
/// same 2048 px cap as plain generation; violations are a 400.
#[derive(Debug, Clone, Serialize, Deserialize, TS, ToSchema)]
pub struct ImagesHiresFix {
    /// Upscale factor over the requested `size`; accepted range
    /// `[1.0, 4.0]`, default 2.0.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<f32>,
    /// Explicit target size `"WxH"` (e.g. `"2048x1152"`); overrides
    /// `scale` when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
    /// Second-pass denoising strength `(0, 1]`; default 0.7.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub denoise: Option<f32>,
    /// Catalog slug or alias of an `upscaler`-kind entry (e.g. an ESRGAN
    /// weight row) for the model-backed hires pass; `None` = the latent
    /// interpolation upscaler. Unknown or wrong-kind slugs are a 400
    /// (`unknown_upscaler`); a modeled pass on a backend that cannot apply
    /// it is a 501 (`upscaler_unsupported`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upscaler: Option<String>,
}

/// Optional VAE tiling policy on [`ImagesGenerationRequest::vae_tiling`].
/// Tiled VAE encode/decode bounds the per-allocation size so large canvases
/// fit consumer GPUs. Tile edges are IMAGE pixels (the engine converts them
/// to latent tiles). Every value is validated and rejected with a 400
/// (`invalid_vae_tiling`), never clamped.
#[derive(Debug, Clone, Serialize, Deserialize, TS, ToSchema)]
pub struct ImagesVaeTiling {
    /// Tiling on/off; omitted = `true`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    /// Tile size as `"WxH"` image pixels (e.g. `"256x256"`); each edge must
    /// be a multiple of 8 in `[32, 2048]`. Omitted = `32x32`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tile: Option<String>,
    /// Tile overlap as a fraction of the tile size in `[0, 0.5]` (the
    /// engine clamps above 0.5, so more is rejected here). Omitted = `0.5`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overlap: Option<f32>,
}

/// One generated image in the `POST /v1/images/generations` response.
#[derive(Debug, Clone, Serialize, TS, ToSchema)]
pub struct ImageB64 {
    /// The generated image bytes (in the requested `output_format`),
    /// base64-encoded (`response_format: "b64_json"`).
    pub b64_json: String,
}

/// One variant a batched generation could not render. Batch responses keep
/// the successful results and name every failed variant; the contact sheet
/// marks its empty cell.
#[derive(Debug, Clone, Serialize, TS, ToSchema)]
pub struct ImageVariantFailure {
    /// Zero-based variant index in the requested batch.
    pub index: u32,
    /// Seed the variant would have used (`seed_base + index`).
    pub seed: u64,
    /// Backend error, verbatim (no caller prompt or image bytes).
    pub error: String,
    /// Human-readable cell label when the request was a grid sweep (omitted
    /// on plain `batch` requests).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cell_name: Option<String>,
}
/// One generated image delivered as a content-addressed artifact instead
/// of inline base64 (`X-Honkbox-Delivery: artifact`). Additive DTO: inline
/// responses never carry this field.
#[derive(Debug, Clone, Serialize, TS, ToSchema)]
pub struct ImageArtifact {
    /// Artifact id (content sha256 hex), the `{id}` of
    /// `GET /v1/artifacts/{id}/bytes`.
    pub artifact_id: String,
    /// MIME type of the stored bytes (`image/png`, `image/jpeg`, ...).
    pub content_type: String,
    /// Length of the stored bytes.
    pub size_bytes: u64,
    /// Registry id (`X-Job-Id`) of the job that produced the image.
    pub job_id: String,
}

/// `POST /v1/images/generations` response: Unix `created` seconds plus one
/// `data` entry per requested image (`n`). In artifact delivery mode
/// (`X-Honkbox-Delivery: artifact`) `data` stays empty and `artifacts`
/// carries the images instead. A batched response names failed variants in
/// `batch_failures` and carries one bounded contact-sheet artifact.
#[derive(Debug, Clone, Serialize, TS, ToSchema)]
pub struct ImagesGenerationResponse {
    /// Creation time, Unix seconds.
    pub created: u64,
    /// One entry per requested image, in order (empty in artifact mode).
    pub data: Vec<ImageB64>,
    /// Advisory notes (`LoRA` license surfacing); omitted when empty.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub warnings: Option<Vec<String>>,
    /// Failed batch variants; omitted on non-batch requests and when every
    /// variant rendered.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub batch_failures: Option<Vec<ImageVariantFailure>>,
    /// Artifact-mode image descriptors; omitted for inline delivery.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub artifacts: Option<Vec<ImageArtifact>>,
    /// Job bundle id written alongside the images, when one was produced.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bundle: Option<String>,
    /// Registry id (`X-Job-Id`) of the generating job, when known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub job_id: Option<String>,
}

/// The bounded `POST /v1/image-ops` op vocabulary (epic-editor-integration).
/// Wire names are the serde names; [`ImageOpKind::ALL`] is the authoritative
/// order for the `GET /v1/capabilities` advertisement. Anything outside this
/// set is a 400 naming the accepted values — the vocabulary is closed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum ImageOpKind {
    /// Resize to an explicit `WxH` (Lanczos3, see [`ImageOpResize`]).
    Resize,
    /// Pixel-exact crop rect (see [`ImageOpCrop`]).
    Crop,
    /// Lossless 90/180/270 rotation (see [`ImageOpRotate`]).
    Rotate,
    /// Convert every pixel to grayscale (no params).
    Grayscale,
    /// Container conversion only — pixels untouched, `output_format`
    /// decides the encoding (no params).
    Format,
    /// Subject matting via the rembg-class HTTP sidecar (no params):
    /// PNG-in/PNG-out RGBA cutout. Non-PNG input is a named 400; an
    /// unconfigured sidecar is an honest 501.
    Matting,
}

impl ImageOpKind {
    /// Every supported op, in advertisement order (`GET /v1/capabilities`
    /// `image_ops.ops` lists exactly these).
    pub const ALL: [ImageOpKind; 6] = [
        ImageOpKind::Resize,
        ImageOpKind::Crop,
        ImageOpKind::Rotate,
        ImageOpKind::Grayscale,
        ImageOpKind::Format,
        ImageOpKind::Matting,
    ];

    /// Wire label (the serde name; also the bundle sidecar `op` value).
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            ImageOpKind::Resize => "resize",
            ImageOpKind::Crop => "crop",
            ImageOpKind::Rotate => "rotate",
            ImageOpKind::Grayscale => "grayscale",
            ImageOpKind::Format => "format",
            ImageOpKind::Matting => "matting",
        }
    }
}

/// `resize` params. Both edges are required (no implicit aspect preservation
/// guess); accepted range `[1, 8192]` per edge with `width * height <=`
/// `16_777_216` px — outside it is a named 400, never a clamp.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct ImageOpResize {
    /// Target width in pixels, `[1, 8192]`.
    pub width: u32,
    /// Target height in pixels, `[1, 8192]`.
    pub height: u32,
}

/// `crop` params. All four values are required; the rect must satisfy
/// `x + width <= input_width` and `y + height <= input_height` (out-of-bounds
/// crops are a named 400, never clamped to the image edge).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct ImageOpCrop {
    /// Left edge of the crop rect, px from x=0.
    pub x: u32,
    /// Top edge of the crop rect, px from y=0.
    pub y: u32,
    /// Crop width in px (at least 1).
    pub width: u32,
    /// Crop height in px (at least 1).
    pub height: u32,
}

/// `rotate` params. Only lossless multiples of a quarter turn are accepted
/// (`90`, `180`, `270`); arbitrary angles would need resampling — rejected
/// with a 400 naming the accepted values, never approximated.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct ImageOpRotate {
    /// Rotation in degrees; accepted values are `90`, `180`, `270`
    /// (clockwise).
    pub degrees: u16,
}

/// One image-op command: the op tag plus exactly that op's params.
/// Param ops are externally tagged single-key objects —
/// `{"resize": {"width": 512, "height": 512}}` — while the no-param ops
/// (`grayscale`, `format`, `matting`) are bare strings (`"grayscale"`), their one and
/// only wire form. The params structs carry `deny_unknown_fields`, so
/// unknown keys inside a params object are a 400; an unknown op tag or the
/// wrong shape (e.g. `{"format": {}}`) is a 400 from parsing itself.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum ImageOpCommand {
    /// Resize to `width`x`height` (Lanczos3 resample — the single fixed
    /// filter keeps bytes deterministic for identical inputs).
    Resize(ImageOpResize),
    /// Crop the rect `x, y, width, height`.
    Crop(ImageOpCrop),
    /// Lossless quarter-turn rotation.
    Rotate(ImageOpRotate),
    /// Grayscale conversion.
    Grayscale,
    /// Re-encode only (container conversion via `output_format`).
    Format,
    /// Subject matting via the rembg-class HTTP sidecar: PNG-in/PNG-out
    /// RGBA cutout (no params; bare `"matting"` string like the other
    /// no-param ops).
    Matting,
}

/// One input image for `POST /v1/image-ops`: a data URI, a prior job
/// bundle's artifact, or a promoted content-addressed artifact id — never
/// a filesystem path, `file://` URL, or remote URL (there is no fetch, so
/// no SSRF surface by construction).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum ImageOpInput {
    /// `data:image/png;base64,…` — only `image/png`, `image/jpeg`,
    /// `image/webp`, and `image/x-exr` payloads are accepted (magic-sniffed
    /// after decode; EXR HDR samples are tonemapped for LDR outputs).
    DataUri(String),
    /// A prior bundle's output artifact (see [`ImageOpArtifact`]).
    Artifact(ImageOpArtifact),
    /// A promoted output's `artifact_id` from a prior `ImageOpOutput`.
    /// Resolved through the artifact registry's id normalizer and the same
    /// container-safety admission gate as every other input.
    ArtifactId {
        /// The promoted content-addressed id (64 lowercase hex chars).
        artifact_id: String,
    },
}

/// An artifact input: one output file of a finished job bundle written by
/// this server (under `<data_dir>/jobs/{bundle}/`). The bundle id is the
/// `ImageOpResponse.bundle` ULID; the index is the zero-based position in
/// that response's `outputs`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct ImageOpArtifact {
    /// Bundle id (ULID string, exactly as a prior response reported it).
    pub bundle: String,
    /// Zero-based artifact index within that bundle.
    pub index: u32,
}

/// Explicit rasterization resolution for a vector (`svg`) input
/// (`TASK-svg-artifact-validation`). The SVG geometry is re-rendered at
/// exactly this many pixels per edge — scaled from the natural viewport at
/// render time, never resampled from rasterized pixels — so the same source
/// and resolution always produce byte-identical output (the deterministic
/// preview contract). Each edge is clamped to the route's existing
/// `[1, 8192]` edge bound; a resolution whose pixel area then exceeds the
/// `svg` row's pixel budget is still a named 400, never downscaled.
/// Ignored for flat-raster inputs; omitted (the default) keeps the natural
/// viewport and byte-identical behavior for every existing request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct ImageOpResolution {
    /// Target width in pixels; values outside `[1, 8192]` are clamped.
    pub width: u32,
    /// Target height in pixels; values outside `[1, 8192]` are clamped.
    pub height: u32,
}

/// `POST /v1/image-ops` request (epic-editor-integration). Bounds are
/// reject-not-clamp everywhere: unknown fields (`deny_unknown_fields`),
/// out-of-range params, oversized batches, and malformed inputs are named
/// 400s — defaults never silently repair an explicit request.
///
/// `request_id` is the ATTEMPT of the idempotency key: the ledger is keyed
/// on the `(consumer, grant, request_id)` triple and checks the canonical
/// command hash separately (command + inputs + output format + compression;
/// the self-declared `client` and `request_id` are excluded). The consumer
/// is the registry-checked caller and `grant` the scope that authorized the
/// write; both are resolved before the ledger is touched, so an unknown
/// credential (401) or a missing grant (403) never creates an entry. The
/// same triple resending the same command replays the first job's response;
/// a different command under the same triple is `409 idempotency-conflict`
/// with `expected_hash` and `got_hash`; another consumer, grant or attempt
/// never replays this one's work. Reuse of an evicted key re-executes.
///
/// Metadata policy (TASK-img-meta-preserve-forward), the same for every op:
/// strip by default. The pipeline decodes to upright pixels and re-encodes
/// them, so EXIF, XMP, IPTC and ICC profiles stay behind by construction;
/// the bundle sidecar records the policy and, per input, what became of its
/// colour profile (`preserved`, `stripped`, `none`).
/// [`preserve_color_profile`](ImageOpRequest::preserve_color_profile) is the
/// one explicit opt-in and covers the ICC profile only.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct ImageOpRequest {
    /// The op plus its params (see [`ImageOpCommand`]).
    pub command: ImageOpCommand,
    /// Input images; `1..=8` (the image-ops batch cap). Each is a data URI
    /// or an artifact reference (see [`ImageOpInput`]); one output is
    /// produced per input, in order.
    pub inputs: Vec<ImageOpInput>,
    /// Output container: `"png"` (default), `"jpeg"`, or `"webp"` — the
    /// same vocabulary as the generation routes; unknown names are a 400.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_format: Option<String>,
    /// JPEG quality in `[0, 100]` (`output_compression` precedent);
    /// non-integer or out-of-range values are a 400, never clamped. Only
    /// applied to `output_format: "jpeg"` (PNG/WebP are lossless here).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_compression: Option<serde_json::Value>,
    /// Free-form caller identity recorded in the bundle sidecar (plugin
    /// name/version, e.g. `"krita-honkbox/1.0"`); `1..=128` chars when
    /// present. Never interpreted, never a credential.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client: Option<String>,
    /// The idempotency attempt, `1..=128` characters of `[A-Za-z0-9_-]` (a
    /// client counter or uuid). Opaque to the server: never parsed. Required
    /// so every submission is retry-safe by construction.
    pub request_id: String,
    /// Opt-in colour-profile carry (`false` when omitted). `true` keeps an
    /// input's RGB ICC profile on its output (and on the JPEG master); a
    /// non-RGB profile is dropped even here. EXIF and XMP never travel on
    /// any op, with or without this flag: their orientation, dimensions and
    /// embedded thumbnail describe the source, and a thumbnail or a GPS IFD
    /// would re-embed the untransformed original and its location. Rejected
    /// for `matting` (`invalid_image_op_matting_profile`): the cutout is the
    /// sidecar's own PNG, never re-encoded here.
    #[serde(default)]
    pub preserve_color_profile: bool,
    /// Optional rasterization resolution for a vector (`svg`) input (see
    /// [`ImageOpResolution`]); omitted keeps the natural viewport. Ignored
    /// for flat-raster inputs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolution: Option<ImageOpResolution>,
}

/// One produced image in the `POST /v1/image-ops` response.
#[derive(Debug, Clone, PartialEq, Serialize, TS, ToSchema)]
pub struct ImageOpOutput {
    /// The produced image bytes (in the requested `output_format`),
    /// base64-encoded. Inline fallback for clients that cannot read the
    /// artifact store; prefer [`ImageOpOutput::artifact_id`] when present.
    pub b64_json: String,
    /// SHA-256 hex digest of the produced bytes (determinism checks).
    pub sha256: String,
    /// Container actually produced (`png` | `jpeg` | `webp`).
    pub format: String,
    /// Stable artifact-store id of these bytes, when promotion succeeded.
    /// Feed it back as [`ImageOpInput::ArtifactId`] after a restart; the
    /// bundle's `ops.json` sidecar records the same id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact_id: Option<String>,
}

/// `POST /v1/image-ops` response: one output per input, in order, plus the
/// job/bundle ids a client needs to poll, cancel, or reference artifacts in
/// follow-up ops.
#[derive(Debug, Clone, PartialEq, Serialize, TS, ToSchema)]
pub struct ImageOpResponse {
    /// Completion time, Unix seconds.
    pub created: u64,
    /// Registry job id (`job_<ulid>`); matches `X-Job-Id`, `GET /v1/jobs`,
    /// and the cancel routes while the job is live.
    pub job_id: String,
    /// The request's idempotency key, verbatim.
    pub request_id: String,
    /// Bundle id (ULID) under `<data_dir>/jobs/{bundle}/` — the handle
    /// legacy [`ImageOpArtifact`] inputs reference. Absent when the server
    /// runs without a data dir or the bundle write failed; durable outputs
    /// are addressed by [`ImageOpOutput::artifact_id`] instead.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bundle: Option<String>,
    /// One entry per input, in order.
    pub outputs: Vec<ImageOpOutput>,
    /// Advisory notes; omitted when empty. A failed bundle write is
    /// ADVISORY, never a failed op: the outputs stay complete and this
    /// carries the documented warning, while `bundle` and output artifact
    /// handles are absent.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub warnings: Option<Vec<String>>,
}

/// `409 idempotency-conflict` body for `POST /v1/image-ops`: the OpenAI-shaped
/// error envelope (`code: "idempotency-conflict"`, `param: "request_id"`)
/// with, beside it, the two lowercase-hex SHA-256 digests of the canonical
/// command bytes that disagreed.
#[derive(Debug, Clone, PartialEq, Serialize, TS, ToSchema)]
pub struct ImageOpIdempotencyConflict {
    /// The error detail.
    pub error: OpenAiErrorDetail,
    /// SHA-256 of the canonical command the key already answered.
    pub expected_hash: String,
    /// SHA-256 of the canonical command this request carried.
    pub got_hash: String,
}

/// Image-ops capability (`Capabilities::image_ops`): the supported op
/// vocabulary of `POST /v1/image-ops`. Present whenever the ops route is
/// compiled into this server (always today); `None` means the route is not
/// mounted and clients must not call it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct ImageOpsCapability {
    /// Supported op wire names (the `ImageOpCommand` tag vocabulary).
    pub ops: Vec<String>,
    /// Subject-matting sidecar liveness (`POST /v1/image-ops` `"matting"`):
    /// `true` only while `HONKBOX_MATTING_URL` names a reachable sidecar.
    /// loop-lore `resolveMattingProvider` reads this as its first choice
    /// (local providers are the fallback when `false`/absent).
    #[serde(default)]
    pub matting_available: bool,
}

/// `POST /v1/images/caption` request (`TASK-caption-alt-text-sidecar`): describe
/// an image and persist a bounded alt-text `caption.json` sidecar into a job
/// bundle without altering existing bundle consumers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct ImageCaptionRequest {
    /// Base64-encoded image bytes (raw base64 or `data:<mime>;base64,<data>`).
    pub image_b64: String,
    /// Optional prompt hint for caption context.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_hint: Option<String>,
    /// Optional existing job bundle id; when omitted a fresh ULID is allocated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job_id: Option<String>,
}

/// `POST /v1/images/caption` response (`TASK-caption-alt-text-sidecar`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct ImageCaptionResponse {
    /// Job bundle id where `caption.json` was written (or allocated).
    pub job_id: String,
    /// Sidecar schema version.
    pub schema_version: u32,
    /// Bounded, single-line alt-text description.
    pub description: String,
    /// Captioner backend identifier.
    pub backend_id: String,
    /// `true` when the raw caption exceeded the character cap and was truncated.
    pub truncated: bool,
    /// Lowercase hex SHA-256 of the decoded image bytes.
    pub image_sha256: String,
    /// `true` when `caption.json` was persisted under `data_dir/jobs/job_id/`.
    pub sidecar_written: bool,
}

#[cfg(test)]
mod grid_sweep_tests {
    use super::{GridAxisKind, GridAxisValue, GridSweepAxis, ImagesGenerationRequest};

    #[test]
    fn closed_axis_vocabulary_round_trips() {
        let payload = serde_json::json!({
            "prompt": "a red fox",
            "grid_axes": [
                { "axis": "sampler", "values": ["euler", "dpm++2m"] },
                { "axis": "steps", "values": [10, 20] },
                { "axis": "cfg", "values": [5.5, 7] },
                { "axis": "seed", "values": [42, 43] },
                { "axis": "model", "values": ["comfy:a.safetensors"] },
                { "axis": "preset", "values": ["cinematic"] },
                { "axis": "prompt", "values": ["sunset"] }
            ]
        });
        let req: ImagesGenerationRequest =
            serde_json::from_value(payload).expect("valid grid sweep request");
        let axes = req.grid_axes.expect("grid_axes present");
        assert_eq!(axes.len(), 7);
        assert_eq!(axes[0].axis, GridAxisKind::Sampler);
        assert_eq!(axes[1].axis, GridAxisKind::Steps);
        assert_eq!(axes[2].axis, GridAxisKind::Cfg);
        assert_eq!(
            axes[2].values,
            vec![GridAxisValue::Float(5.5), GridAxisValue::Int(7)]
        );
        assert_eq!(axes[3].axis, GridAxisKind::Seed);
        assert_eq!(axes[4].axis, GridAxisKind::Model);
        assert_eq!(axes[5].axis, GridAxisKind::Preset);
        assert_eq!(axes[6].axis, GridAxisKind::Prompt);
    }

    #[test]
    fn rejects_unknown_and_raw_axis_names() {
        for forbidden in ["path", "url", "command", "code", "raw_json", "scheduler"] {
            let raw = serde_json::json!({
                "axis": forbidden,
                "values": ["x"]
            });
            assert!(
                serde_json::from_value::<GridSweepAxis>(raw).is_err(),
                "axis {forbidden:?} must be rejected"
            );
        }
    }

    #[test]
    fn rejects_unknown_fields_on_axis_declaration() {
        let raw = serde_json::json!({
            "axis": "steps",
            "values": [10],
            "extra": true
        });
        assert!(serde_json::from_value::<GridSweepAxis>(raw).is_err());
    }

    #[test]
    fn existing_request_without_grid_axes_stays_compatible() {
        let req: ImagesGenerationRequest =
            serde_json::from_value(serde_json::json!({ "prompt": "a fox", "batch": 4 }))
                .expect("plain batch request");
        assert!(req.grid_axes.is_none());
        assert_eq!(req.batch, Some(4));
    }
}
