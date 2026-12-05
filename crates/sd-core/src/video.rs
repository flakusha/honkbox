//! Native video generation seam (`TASK-video-ffi-spike`).
//!
//! Safe wrapper over the pinned stable-diffusion.cpp video C API, exposed
//! through the `0009-video-generation-api` vendor patch. The pure contract
//! — family frame alignment, the operator license gate, request validation
//! and the owned evidence writers — compiles always, so the default
//! `test:core` run covers it. The two functions that load weights
//! (`probe_support`, `generate_clip`) compile only behind the `video`
//! feature: no route, DTO, job kind or capability touches them until one
//! license-cleared local clip exists.

use std::fmt;
use std::path::Path;
use std::path::PathBuf;
#[cfg(feature = "video")]
use std::sync::Arc;
#[cfg(feature = "video")]
use std::sync::atomic::AtomicBool;
#[cfg(feature = "video")]
use std::sync::atomic::Ordering;
#[cfg(feature = "video")]
use std::time::Duration;

use image::ImageEncoder as _;

/// Longest frame edge in pixels accepted by a spike request.
pub const MAX_VIDEO_EDGE: u32 = 1024;
/// Most frames one spike request may ask for (covers LTX `8k + 1` at
/// `k = 12` and H3 `17k + 5` at `k = 5`).
pub const MAX_VIDEO_FRAMES: u32 = 97;
/// Fewest frames one spike request may ask for (H3 minimum).
pub const MIN_VIDEO_FRAMES: u32 = 5;
/// Highest fps one spike request may ask for.
pub const MAX_VIDEO_FPS: u32 = 30;
/// H3 runs at 24 fps; the engine overrides anything else.
pub const H3_FPS: u32 = 24;
/// Width and height align down to multiples of 32 on the pin.
pub const SPATIAL_ALIGN: u32 = 32;

/// Video family the checkpoint implements.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoFamily {
    /// MiniMax-H3 (`T2VA`, `I2VA`, `FL2VA`, `Ref2VA` on the pin).
    H3,
    /// LTX-2 (`T2V`, `I2V` on the pin).
    Ltx,
}

impl VideoFamily {
    /// Parse a family name (`h3`, `minimax-h3`, `ltx`, `ltx-2`).
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "h3" | "minimax-h3" => Some(Self::H3),
            "ltx" | "ltx-2" => Some(Self::Ltx),
            _ => None,
        }
    }

    /// Stable family name for sidecars and evidence.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::H3 => "h3",
            Self::Ltx => "ltx",
        }
    }

    /// Community license id the operator must accept before weights load.
    /// Recording the id is not legal advice; the territory (H3 excludes
    /// the EU, UK, South Korea and USA) and revenue gates (H3 above $20M
    /// yearly revenue, LTX-2.x at $10M) stay the operator review the spike
    /// refuses to stand in for.
    #[must_use]
    pub fn license_id(self) -> &'static str {
        match self {
            Self::H3 => "minimax-h3-community",
            Self::Ltx => "ltx-community",
        }
    }
}

/// H3 frame rule: `17k + 5`, minimum 5.
#[must_use]
pub fn h3_frames(requested: u32) -> u32 {
    if requested <= 5 {
        return 5;
    }
    5 + requested.saturating_sub(5).div_ceil(17).saturating_mul(17)
}

/// LTX frame rule: `8k + 1`.
#[must_use]
pub fn ltx_frames(requested: u32) -> u32 {
    if requested <= 1 {
        return 1;
    }
    1 + requested.saturating_sub(1).div_ceil(8).saturating_mul(8)
}

/// Align a requested count to the family rule.
#[must_use]
pub fn aligned_frames(family: VideoFamily, requested: u32) -> u32 {
    match family {
        VideoFamily::H3 => h3_frames(requested),
        VideoFamily::Ltx => ltx_frames(requested),
    }
}

/// Align an edge down to a multiple of 32, never below 32.
#[must_use]
pub fn aligned_edge(edge: u32) -> u32 {
    (edge / SPATIAL_ALIGN * SPATIAL_ALIGN).max(SPATIAL_ALIGN)
}

/// Spike request failures: bad bounds, an uncleared license, a backend
/// refusal. Hand-rolled like `SdError`; no anyhow/thiserror.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VideoError {
    /// A request bound is out of range; names the field and the value.
    InvalidRequest(String),
    /// Weights may not load: the operator acceptance does not match the
    /// family license id. The sidecar records the refusal, never a bypass.
    LicenseNotCleared {
        /// Family whose checkpoint was requested.
        family: &'static str,
        /// License id that was offered.
        offered: String,
    },
    /// Context creation or the support probe failed.
    ContextFailed(String),
    /// The engine refused the generation.
    GenerateFailed(String),
    /// The engine returned success with zero frames.
    EmptyFrames,
    /// A frame arrived in an undecodable channel layout.
    ChannelUnsupported(u32),
    /// A cancel arrived before the FFI call ran.
    Cancelled,
    /// Evidence IO failed.
    Io(String),
}

impl fmt::Display for VideoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRequest(what) => write!(f, "invalid video request: {what}"),
            Self::LicenseNotCleared { family, offered } => write!(
                f,
                "checkpoint license not cleared for {family}: offered {offered:?}; \
                 record the exact checkpoint license and operator acceptance first"
            ),
            Self::ContextFailed(e) => write!(f, "video context failed: {e}"),
            Self::GenerateFailed(e) => write!(f, "video generation failed: {e}"),
            Self::EmptyFrames => write!(f, "video generation returned zero frames"),
            Self::ChannelUnsupported(c) => {
                write!(f, "video frame has undecodable channel count {c}")
            }
            Self::Cancelled => write!(f, "video generation cancelled before start"),
            Self::Io(e) => write!(f, "video evidence IO failed: {e}"),
        }
    }
}

impl std::error::Error for VideoError {}

/// Refuse to load weights until the operator acceptance names the exact
/// family license id. Call this before any context creation.
pub fn ensure_license_cleared(family: VideoFamily, acceptance: &str) -> Result<(), VideoError> {
    if acceptance == family.license_id() {
        Ok(())
    } else {
        Err(VideoError::LicenseNotCleared {
            family: family.as_str(),
            offered: acceptance.to_owned(),
        })
    }
}

/// Bounded text-to-video spike request.
#[derive(Debug, Clone)]
pub struct VideoClipRequest {
    /// Video family the checkpoint implements.
    pub family: VideoFamily,
    /// Text prompt.
    pub prompt: String,
    /// Negative prompt (empty = none).
    pub negative_prompt: String,
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Requested frame count (aligned to the family rule).
    pub frames: u32,
    /// Requested fps (H3 is forced to 24).
    pub fps: u32,
    /// RNG seed.
    pub seed: i64,
    /// Denoising steps.
    pub steps: u32,
    /// Classifier-free guidance scale.
    pub cfg: f32,
}

/// Request with family alignment and the effective fps applied.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ValidatedClipRequest {
    /// 32-px aligned width.
    pub width: u32,
    /// 32-px aligned height.
    pub height: u32,
    /// Family-aligned frame count.
    pub frames: u32,
    /// Effective fps (24 for H3, the request for LTX).
    pub fps: u32,
    /// Denoising steps.
    pub steps: u32,
    /// RNG seed.
    pub seed: i64,
}

impl VideoClipRequest {
    /// Check bounds and apply family alignment; the engine receives only
    /// the returned values.
    pub fn validate(&self) -> Result<ValidatedClipRequest, VideoError> {
        if self.width == 0 || self.height == 0 {
            return Err(VideoError::InvalidRequest(
                "dimensions must be positive".into(),
            ));
        }
        if self.width.max(self.height) > MAX_VIDEO_EDGE {
            return Err(VideoError::InvalidRequest(format!(
                "edge exceeds {MAX_VIDEO_EDGE}"
            )));
        }
        if self.frames < MIN_VIDEO_FRAMES || self.frames > MAX_VIDEO_FRAMES {
            return Err(VideoError::InvalidRequest(format!(
                "frames must be {MIN_VIDEO_FRAMES}..={MAX_VIDEO_FRAMES}"
            )));
        }
        if self.fps == 0 || self.fps > MAX_VIDEO_FPS {
            return Err(VideoError::InvalidRequest(format!(
                "fps must be 1..={MAX_VIDEO_FPS}"
            )));
        }
        if self.steps == 0 {
            return Err(VideoError::InvalidRequest("steps must be positive".into()));
        }
        if !self.cfg.is_finite() || self.cfg <= 0.0 {
            return Err(VideoError::InvalidRequest(
                "cfg must be finite positive".into(),
            ));
        }
        Ok(ValidatedClipRequest {
            width: aligned_edge(self.width),
            height: aligned_edge(self.height),
            frames: aligned_frames(self.family, self.frames),
            fps: match self.family {
                VideoFamily::H3 => H3_FPS,
                VideoFamily::Ltx => self.fps,
            },
            steps: self.steps,
            seed: self.seed,
        })
    }
}

/// One decoded RGBA8 frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClipFrame {
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Row-major RGBA8 pixels.
    pub rgba: Vec<u8>,
}

/// Decoded audio track of a clip, when the component set decodes audio.
#[derive(Debug, Clone, PartialEq)]
pub struct ClipAudio {
    /// Sample rate in Hz.
    pub sample_rate: u32,
    /// Channel count.
    pub channels: u32,
    /// Interleaved samples.
    pub samples: Vec<f32>,
}

/// Owned spike result: ordered frames, the effective fps, optional audio
/// and the engine generation info. No engine memory is borrowed.
#[derive(Debug, Clone)]
pub struct VideoClip {
    /// Ordered decoded frames, never empty.
    pub frames: Vec<ClipFrame>,
    /// Effective fps reported by the engine.
    pub fps: u32,
    /// Decoded audio, when the loaded set includes an audio VAE.
    pub audio: Option<ClipAudio>,
    /// Engine `generation_info` (`sdcpp.generation/v1`); empty when absent.
    pub generation_info: String,
}

impl VideoClip {
    /// Copy a vendored result into owned values; refuses empty frames and
    /// pixel layouts that are not RGBA8-shaped.
    pub fn from_output(output: diffusion_rs::api::VideoOutput) -> Result<Self, VideoError> {
        if output.frames.is_empty() {
            return Err(VideoError::EmptyFrames);
        }
        let fps = u32::try_from(output.fps)
            .map_err(|_| VideoError::InvalidRequest("engine fps out of range".into()))?;
        let mut frames = Vec::with_capacity(output.frames.len());
        for frame in output.frames {
            let expected = (frame.width as usize)
                .checked_mul(frame.height as usize)
                .and_then(|px| px.checked_mul(4))
                .ok_or_else(|| VideoError::InvalidRequest("frame size overflow".into()))?;
            if frame.pixels.len() != expected {
                return Err(VideoError::InvalidRequest("frame pixel mismatch".into()));
            }
            frames.push(ClipFrame {
                width: frame.width,
                height: frame.height,
                rgba: frame.pixels,
            });
        }
        Ok(Self {
            frames,
            fps,
            audio: output.audio.map(|a| ClipAudio {
                sample_rate: a.sample_rate,
                channels: a.channels,
                samples: a.samples,
            }),
            generation_info: output.generation_info,
        })
    }

    /// Sidecar timeline: fps, frame count, dimensions, audio metadata and
    /// the engine info. The prompt rides along — a local bundle already
    /// records what it was asked to render.
    #[must_use]
    pub fn timeline_json(&self, request: &ValidatedClipRequest, prompt: &str) -> serde_json::Value {
        let first = self.frames.first();
        serde_json::json!({
            "fps": self.fps,
            "frame_count": self.frames.len(),
            "width": first.map_or(0, |f| f.width),
            "height": first.map_or(0, |f| f.height),
            "seed": request.seed,
            "steps": request.steps,
            "prompt": prompt,
            "audio": self.audio.as_ref().map(|a| serde_json::json!({
                "sample_rate": a.sample_rate,
                "channels": a.channels,
                "sample_count": a.samples.len(),
            })),
            "generation_info": self.generation_info,
        })
    }

    /// Write ordered `frame_{nn}.png` files, `timeline.json` and `audio.wav`
    /// when audio is present. Plain writes here; atomic rename stays the
    /// bundle layer job.
    pub fn write_evidence(
        &self,
        dir: &Path,
        request: &ValidatedClipRequest,
        prompt: &str,
    ) -> Result<EvidencePaths, VideoError> {
        std::fs::create_dir_all(dir).map_err(|e| VideoError::Io(e.to_string()))?;
        let mut frames = Vec::with_capacity(self.frames.len());
        for (index, frame) in self.frames.iter().enumerate() {
            let name = format!("frame_{index:02}.png");
            let mut png = Vec::new();
            image::codecs::png::PngEncoder::new(&mut png)
                .write_image(
                    &frame.rgba,
                    frame.width,
                    frame.height,
                    image::ExtendedColorType::Rgba8,
                )
                .map_err(|e| VideoError::Io(e.to_string()))?;
            let path = dir.join(&name);
            std::fs::write(&path, png).map_err(|e| VideoError::Io(e.to_string()))?;
            frames.push(path);
        }
        let timeline = dir.join("timeline.json");
        let text = serde_json::to_string_pretty(&self.timeline_json(request, prompt))
            .map_err(|e| VideoError::Io(e.to_string()))?;
        std::fs::write(&timeline, text).map_err(|e| VideoError::Io(e.to_string()))?;
        let audio = match &self.audio {
            None => None,
            Some(track) => {
                let path = dir.join("audio.wav");
                std::fs::write(&path, encode_wav(track))
                    .map_err(|e| VideoError::Io(e.to_string()))?;
                Some(path)
            }
        };
        Ok(EvidencePaths {
            frames,
            timeline,
            audio,
        })
    }
}

/// Paths `write_evidence` produced.
#[derive(Debug, Clone)]
pub struct EvidencePaths {
    /// Ordered frame PNGs.
    pub frames: Vec<PathBuf>,
    /// Timeline sidecar.
    pub timeline: PathBuf,
    /// WAV audio, when the clip has audio.
    pub audio: Option<PathBuf>,
}

/// Minimal PCM16 WAV writer for an interleaved f32 track.
#[must_use]
#[allow(clippy::cast_possible_truncation)] // samples clamp to [-1, 1] first, so scaled magnitudes fit i16
pub fn encode_wav(track: &ClipAudio) -> Vec<u8> {
    let mut pcm = Vec::with_capacity(track.samples.len().saturating_mul(2));
    for sample in &track.samples {
        let quantized = (sample.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        pcm.extend_from_slice(&quantized.to_le_bytes());
    }
    let channels = u16::try_from(track.channels.max(1)).unwrap_or(u16::MAX);
    let data_len = u32::try_from(pcm.len()).unwrap_or(u32::MAX);
    let mut wav = Vec::with_capacity(44 + pcm.len());
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&36u32.saturating_add(data_len).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&channels.to_le_bytes());
    wav.extend_from_slice(&track.sample_rate.to_le_bytes());
    wav.extend_from_slice(
        &track
            .sample_rate
            .saturating_mul(u32::from(channels))
            .saturating_mul(2)
            .to_le_bytes(),
    );
    wav.extend_from_slice(&channels.saturating_mul(2).to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_len.to_le_bytes());
    wav.extend_from_slice(&pcm);
    wav
}

/// Checkpoint component set for one spike context. Exactly one of `model`
/// (single-file compat) or `diffusion_model` (split-arch slot) is required;
/// the rest wire the matching slots when present.
#[derive(Debug, Clone, Default)]
pub struct VideoComponents {
    /// Single-file checkpoint (e.g. a distilled LTX file).
    pub model: Option<PathBuf>,
    /// Split-arch diffusion model (e.g. the H3 transformer).
    pub diffusion_model: Option<PathBuf>,
    /// Video VAE (e.g. the LTX conv VAE).
    pub vae: Option<PathBuf>,
    /// LLM text encoder (e.g. H3 Qwen3-VL).
    pub llm: Option<PathBuf>,
    /// T5-class text encoder.
    pub t5xxl: Option<PathBuf>,
    /// CLIP-L text encoder.
    pub clip_l: Option<PathBuf>,
}

/// What the support probe learned: a support bit plus the engine version
/// name. A `true` bit is not a generation proof; pair it with one real
/// clip before claiming the family works.
#[derive(Debug, Clone)]
pub struct VideoSupport {
    /// `sd_ctx_supports_video_generation` on the loaded context.
    pub supported: bool,
    /// `sd_get_model_version_name` (`Unknown` when the engine has no name).
    pub version: String,
}

/// Build the vendor model config from spike components.
#[cfg(feature = "video")]
fn build_model_config(
    components: &VideoComponents,
) -> Result<diffusion_rs::api::ModelConfig, VideoError> {
    if components.model.is_none() && components.diffusion_model.is_none() {
        return Err(VideoError::InvalidRequest(
            "one of model or diffusion_model is required".into(),
        ));
    }
    let mut builder = diffusion_rs::api::ModelConfigBuilder::default();
    if let Some(path) = &components.model {
        builder.model(path.clone());
    }
    if let Some(path) = &components.diffusion_model {
        builder.diffusion_model(path.clone());
    }
    if let Some(path) = &components.vae {
        builder.vae(path.clone());
    }
    if let Some(path) = &components.llm {
        builder.llm(path.clone());
    }
    if let Some(path) = &components.t5xxl {
        builder.t5xxl(path.clone());
    }
    if let Some(path) = &components.clip_l {
        builder.clip_l(path.clone());
    }
    builder.vae_tiling(true);
    builder
        .build()
        .map_err(|e| VideoError::ContextFailed(e.to_string()))
}

/// Probe a context built from local components for native video support.
/// Loads weights: call `ensure_license_cleared` first.
#[cfg(feature = "video")]
pub fn probe_support(components: &VideoComponents) -> Result<VideoSupport, VideoError> {
    let mut model = build_model_config(components)?;
    let (supported, version) = diffusion_rs::api::video_support_probe(&mut model)
        .map_err(|e| VideoError::ContextFailed(e.to_string()))?;
    Ok(VideoSupport { supported, version })
}

/// Run one bounded clip from a license-cleared local component set. The
/// license gate runs before any weight loads; a cancel set before the FFI
/// call answers `Cancelled` without touching the model.
#[cfg(feature = "video")]
pub fn generate_clip(
    components: &VideoComponents,
    acceptance: &str,
    request: &VideoClipRequest,
    cancel: &AtomicBool,
) -> Result<VideoClip, VideoError> {
    ensure_license_cleared(request.family, acceptance)?;
    let valid = request.validate()?;
    if cancel.load(Ordering::Acquire) {
        return Err(VideoError::Cancelled);
    }
    let mut model = build_model_config(components)?;
    let vendor_request = diffusion_rs::api::VideoRequest {
        prompt: request.prompt.clone(),
        negative_prompt: request.negative_prompt.clone(),
        width: i32::try_from(valid.width)
            .map_err(|_| VideoError::InvalidRequest("width out of range".into()))?,
        height: i32::try_from(valid.height)
            .map_err(|_| VideoError::InvalidRequest("height out of range".into()))?,
        video_frames: i32::try_from(valid.frames)
            .map_err(|_| VideoError::InvalidRequest("frames out of range".into()))?,
        fps: i32::try_from(valid.fps)
            .map_err(|_| VideoError::InvalidRequest("fps out of range".into()))?,
        seed: valid.seed,
        sample_steps: i32::try_from(request.steps)
            .map_err(|_| VideoError::InvalidRequest("steps out of range".into()))?,
        cfg_scale: request.cfg,
    };
    // Relay a caller-side cancel flag into the vendored handle, mirroring
    // the image path: the flag re-fires every poll so a cancel racing the
    // engine reset still latches.
    let handle = diffusion_rs::api::CancelHandle::new();
    let relay = handle.clone();
    let stop = Arc::new(AtomicBool::new(false));
    let output = std::thread::scope(|scope| {
        let done = Arc::clone(&stop);
        let pump = scope.spawn(move || {
            while !done.load(Ordering::Relaxed) {
                if cancel.load(Ordering::Acquire) {
                    relay.cancel();
                }
                std::thread::sleep(Duration::from_millis(25));
            }
        });
        let out = diffusion_rs::api::gen_video(&mut model, &vendor_request, Some(&handle));
        stop.store(true, Ordering::Relaxed);
        let _ = pump.join();
        out
    });
    match output {
        Err(diffusion_rs::api::DiffusionError::Cancelled) => Err(VideoError::Cancelled),
        Err(other) => Err(VideoError::GenerateFailed(other.to_string())),
        Ok(output) => VideoClip::from_output(output),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request() -> VideoClipRequest {
        VideoClipRequest {
            family: VideoFamily::H3,
            prompt: "a lantern".to_owned(),
            negative_prompt: String::new(),
            width: 320,
            height: 192,
            frames: 33,
            fps: 24,
            seed: 7,
            steps: 8,
            cfg: 7.0,
        }
    }

    #[test]
    fn h3_frames_follow_17k_plus_5() {
        assert_eq!(h3_frames(0), 5);
        assert_eq!(h3_frames(5), 5);
        assert_eq!(h3_frames(6), 22);
        assert_eq!(h3_frames(22), 22);
        assert_eq!(h3_frames(23), 39);
        assert_eq!(h3_frames(90), 90);
    }

    #[test]
    fn ltx_frames_follow_8k_plus_1() {
        assert_eq!(ltx_frames(0), 1);
        assert_eq!(ltx_frames(9), 9);
        assert_eq!(ltx_frames(10), 17);
        assert_eq!(ltx_frames(33), 33);
        assert_eq!(ltx_frames(34), 41);
    }

    #[test]
    fn edges_align_down_to_32() {
        assert_eq!(aligned_edge(320), 320);
        assert_eq!(aligned_edge(321), 320);
        assert_eq!(aligned_edge(192), 192);
        assert_eq!(aligned_edge(31), 32);
    }

    #[test]
    fn license_gate_refuses_anything_but_the_family_id() {
        assert!(ensure_license_cleared(VideoFamily::H3, "minimax-h3-community").is_ok());
        assert!(ensure_license_cleared(VideoFamily::Ltx, "ltx-community").is_ok());
        let err =
            ensure_license_cleared(VideoFamily::H3, "ltx-community").expect_err("cross family");
        let message = err.to_string();
        assert!(message.contains("h3"));
        assert!(message.contains("ltx-community"));
        assert!(ensure_license_cleared(VideoFamily::Ltx, "").is_err());
    }

    #[test]
    fn validation_rejects_out_of_bounds() {
        let mut req = request();
        req.width = 0;
        assert!(req.validate().is_err());
        req = request();
        req.width = 2048;
        assert!(req.validate().is_err());
        req = request();
        req.frames = 4;
        assert!(req.validate().is_err());
        req = request();
        req.frames = 200;
        assert!(req.validate().is_err());
        req = request();
        req.fps = 0;
        assert!(req.validate().is_err());
        req = request();
        req.steps = 0;
        assert!(req.validate().is_err());
        req = request();
        req.cfg = f32::NAN;
        assert!(req.validate().is_err());
    }

    #[test]
    fn validation_applies_family_alignment_and_h3_fps() {
        let valid = request().validate().expect("valid");
        assert_eq!(valid.frames, 39);
        assert_eq!(valid.fps, H3_FPS);
        let mut ltx = request();
        ltx.family = VideoFamily::Ltx;
        ltx.fps = 25;
        let valid = ltx.validate().expect("valid ltx");
        assert_eq!(valid.frames, 33);
        assert_eq!(valid.fps, 25);
    }

    #[test]
    fn from_output_refuses_empty_or_misshapen_frames() {
        let empty = diffusion_rs::api::VideoOutput {
            frames: Vec::new(),
            fps: 24,
            audio: None,
            generation_info: String::new(),
        };
        assert_eq!(
            VideoClip::from_output(empty).expect_err("empty"),
            VideoError::EmptyFrames
        );
        let bad = diffusion_rs::api::VideoOutput {
            frames: vec![diffusion_rs::api::VideoFrame {
                width: 4,
                height: 4,
                pixels: vec![0; 10],
            }],
            fps: 24,
            audio: None,
            generation_info: String::new(),
        };
        assert!(VideoClip::from_output(bad).is_err());
    }

    #[test]
    fn timeline_and_evidence_carry_frames_fps_and_audio() {
        let clip = VideoClip {
            frames: vec![
                ClipFrame {
                    width: 4,
                    height: 4,
                    rgba: vec![9; 64],
                },
                ClipFrame {
                    width: 4,
                    height: 4,
                    rgba: vec![9; 64],
                },
            ],
            fps: 24,
            audio: Some(ClipAudio {
                sample_rate: 32000,
                channels: 2,
                samples: vec![0.0, 0.5, -0.5, 0.0],
            }),
            generation_info: "info".to_owned(),
        };
        let valid = request().validate().expect("valid");
        let timeline = clip.timeline_json(&valid, "a lantern");
        assert_eq!(timeline["frame_count"], 2);
        assert_eq!(timeline["fps"], 24);
        assert_eq!(timeline["audio"]["sample_rate"], 32000);
        let dir = std::env::temp_dir().join(format!(
            "honkbox-video-evidence-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos()),
        ));
        let paths = clip
            .write_evidence(&dir, &valid, "a lantern")
            .expect("evidence");
        assert_eq!(paths.frames.len(), 2);
        assert!(paths.audio.is_some());
        let png = std::fs::read(&paths.frames[0]).expect("frame");
        assert_eq!(&png[1..4], b"PNG");
        let text = std::fs::read_to_string(&paths.timeline).expect("timeline");
        assert!(text.contains("frame_count"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn wav_writer_emits_riff_with_data() {
        let track = ClipAudio {
            sample_rate: 8000,
            channels: 1,
            samples: vec![0.0, 1.0, -1.0],
        };
        let wav = encode_wav(&track);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(&wav[12..16], b"fmt ");
        assert_eq!(&wav[36..40], b"data");
        let data_len = u32::from_le_bytes(wav[40..44].try_into().expect("len")) as usize;
        assert_eq!(data_len, 6);
        assert_eq!(wav.len(), 44 + 6);
    }

    #[test]
    #[cfg(feature = "video")]
    fn cancel_before_start_refuses_without_loading() {
        let cancel = AtomicBool::new(true);
        let err = generate_clip(
            &VideoComponents::default(),
            "minimax-h3-community",
            &request(),
            &cancel,
        )
        .expect_err("cancelled");
        assert_eq!(err, VideoError::Cancelled);
    }
}
