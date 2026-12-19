// hint: Logic and cosmetic changes overlap. Resolve logic first, then reformat.
//! Video-upscale entry seam (`TASK-upscale-video-entry`).
//!
//! Safe wrapper over the pinned stable-diffusion.cpp video-upscaler C
//! API (`new_video_upscaler_ctx` / `upscale_video`, exposed through the
//! `0010-video-upscale-api` vendor patch): SeedVR2 first, the RelayVSR
//! reference window second — the engine picks by checkpoint. The pure
//! contract — equal-dimensions validation, the vendor chunk/window
//! rules and their defaults — compiles always, so the default
//! `test:core` run covers it. The function that loads weights
//! (`upscale_video`) compiles only behind the `video` feature, mirroring
//! [`crate::video`]: no route, DTO or job kind touches it yet (the
//! clip enumerator, sidecar, VRAM estimate and cancel tickets own
//! those layers).
//!
//! Weights are user-supplied local files (`diffusion_model` + `vae`
//! paths); nothing is downloaded here.

#[cfg(feature = "video")]
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;

use crate::video::VideoClip;
use crate::video::{ClipFrame, MAX_VIDEO_FRAMES, VideoError};

/// `SeedVR2` temporal chunk default (vendor `sd_video_upscale_params_init`):
/// independent chunks of input frames.
pub const DEFAULT_TEMPORAL_CHUNK_SIZE: u32 = 5;
/// `RelayVSR` reference-window default (vendor init), endpoints included.
pub const DEFAULT_WINDOW_SIZE: u32 = 16;

/// Video-upscale model family; the engine selects the implementation by
/// checkpoint architecture, this only picks which vendor knob applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoUpscaleKind {
    /// `SeedVR2`: temporal chunks of `temporal_chunk_size` frames.
    SeedVr2,
    /// `RelayVSR`: sliding reference window of `window_size` frames.
    RelayVsr,
}

/// Bounded video-upscale request: one FFI call over an RGBA frame array.
#[derive(Debug, Clone)]
pub struct VideoUpscaleRequest {
    /// Which vendor knob governs chunking.
    pub kind: VideoUpscaleKind,
    /// Ordered input frames; all must share dimensions and carry
    /// `width * height * 4` RGBA bytes (the vendor takes RGB, the
    /// wrapper strips alpha).
    pub frames: Vec<ClipFrame>,
    /// Frames per second; must be positive (the vendor refuses 0).
    pub fps: u32,
    /// RNG seed.
    pub seed: i64,
    /// `SeedVR2` chunk size; `None` = [`DEFAULT_TEMPORAL_CHUNK_SIZE`].
    /// Must be 1 or `4n + 1` (vendor header rule).
    pub temporal_chunk_size: Option<u32>,
    /// `RelayVSR` window size; `None` = [`DEFAULT_WINDOW_SIZE`].
    pub window_size: Option<u32>,
    /// Explicit output scale; 0 = engine default. `RelayVSR` requires
    /// 2 or 4 (matching both checkpoints).
    pub upscale_factor: u32,
}

/// Request with vendor defaults applied and bounds checked; the engine
/// receives only these values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ValidatedVideoUpscale {
    /// Shared input frame width.
    pub width: u32,
    /// Shared input frame height.
    pub height: u32,
    /// Input frame count.
    pub frame_count: u32,
    /// Frames per second.
    pub fps: u32,
    /// RNG seed.
    pub seed: i64,
    /// Effective `SeedVR2` chunk size.
    pub temporal_chunk_size: u32,
    /// Effective `RelayVSR` window size.
    pub window_size: u32,
    /// Effective upscale factor (0 = engine default).
    pub upscale_factor: u32,
}

impl VideoUpscaleRequest {
    /// Check bounds and apply vendor defaults. Equal dimensions are
    /// enforced here (the vendor refuses a ragged array too, but a
    /// named field beats an engine log line).
    pub fn validate(&self) -> Result<ValidatedVideoUpscale, VideoError> {
        let first = self
            .frames
            .first()
            .ok_or_else(|| VideoError::InvalidRequest("frames must be nonempty".into()))?;
        if self.frames.len() > MAX_VIDEO_FRAMES as usize {
            return Err(VideoError::InvalidRequest(format!(
                "frames must be at most {MAX_VIDEO_FRAMES} per upscale call"
            )));
        }
        if first.width == 0 || first.height == 0 {
            return Err(VideoError::InvalidRequest(
                "frame dimensions must be positive".into(),
            ));
        }
        for frame in &self.frames {
            if frame.width != first.width || frame.height != first.height {
                return Err(VideoError::InvalidRequest(
                    "all frames must have equal dimensions".into(),
                ));
            }
            let expected = (frame.width as usize)
                .checked_mul(frame.height as usize)
                .and_then(|px| px.checked_mul(4))
                .ok_or_else(|| VideoError::InvalidRequest("frame size overflow".into()))?;
            if frame.rgba.len() != expected {
                return Err(VideoError::InvalidRequest(
                    "frame pixel mismatch: rgba len must be width*height*4".into(),
                ));
            }
        }
        if self.fps == 0 {
            return Err(VideoError::InvalidRequest("fps must be positive".into()));
        }
        let temporal_chunk_size = self
            .temporal_chunk_size
            .unwrap_or(DEFAULT_TEMPORAL_CHUNK_SIZE);
        // `SeedVR2` chunks are 1 or 4n+1 independent temporal chunks
        // (stable-diffusion.h sd_video_upscale_params_t).
        if temporal_chunk_size == 0 || !(temporal_chunk_size - 1).is_multiple_of(4) {
            return Err(VideoError::InvalidRequest(
                "temporal_chunk_size must be 1 or 4n+1".into(),
            ));
        }
        let window_size = self.window_size.unwrap_or(DEFAULT_WINDOW_SIZE);
        if window_size == 0 {
            return Err(VideoError::InvalidRequest(
                "window_size must be positive".into(),
            ));
        }
        // RelayVSR's explicit scale must match both checkpoints (2 or 4);
        // 0 keeps the engine default.
        if self.kind == VideoUpscaleKind::RelayVsr && !matches!(self.upscale_factor, 0 | 2 | 4) {
            return Err(VideoError::InvalidRequest(
                "`RelayVSR` upscale_factor must be 0 (engine default), 2, or 4".into(),
            ));
        }
        // The scaled output must stay addressable: bound the factor against
        // the (shared) frame dimensions before any backend multiplies.
        if self.upscale_factor > 1
            && (first.width.checked_mul(self.upscale_factor).is_none()
                || first.height.checked_mul(self.upscale_factor).is_none())
        {
            return Err(VideoError::InvalidRequest(
                "upscaled frame size overflow".into(),
            ));
        }
        Ok(ValidatedVideoUpscale {
            width: first.width,
            height: first.height,
            frame_count: u32::try_from(self.frames.len())
                .map_err(|_| VideoError::InvalidRequest("frame count overflow".into()))?,
            fps: self.fps,
            seed: self.seed,
            temporal_chunk_size,
            window_size,
            upscale_factor: self.upscale_factor,
        })
    }
}

/// One contiguous clip of the input frame list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClipSpan {
    /// Index of the first source frame.
    pub start: usize,
    /// Number of source frames in the clip.
    pub len: usize,
    /// Frames padded by repeating the last source frame (`SeedVR2` chunk
    /// alignment); dropped again when results are concatenated.
    pub padding: usize,
}

/// Round a frame count up to the next `SeedVR2` chunk length (1 or 4n+1).
#[must_use]
pub fn align_chunk_frames(frames: u32) -> u32 {
    if frames <= 1 {
        1
    } else {
        1 + frames.saturating_sub(1).div_ceil(4).saturating_mul(4)
    }
}

/// Split `frame_count` frames into non-overlapping clips of at most
/// `clip_frames`. For `SeedVR2` (`align_last`) the final clip is padded to
/// the next 1-or-4n+1 length; `RelayVSR` keeps the remainder as-is.
#[must_use]
pub fn plan_clips(frame_count: usize, clip_frames: u32, align_last: bool) -> Vec<ClipSpan> {
    let clip_frames = clip_frames.max(1) as usize;
    let mut spans = Vec::new();
    let mut start = 0usize;
    while start < frame_count {
        let len = (frame_count - start).min(clip_frames);
        let padding = if align_last && start + len == frame_count {
            let aligned = align_chunk_frames(u32::try_from(len).unwrap_or(u32::MAX)) as usize;
            aligned - len
        } else {
            0
        };
        spans.push(ClipSpan {
            start,
            len,
            padding,
        });
        start += len;
    }
    spans
}

/// Frame buffer for one clip: the source span plus repeated final frames.
fn clip_frames(frames: &[ClipFrame], span: ClipSpan) -> Vec<ClipFrame> {
    let mut out: Vec<ClipFrame> = frames[span.start..span.start + span.len].to_vec();
    if let Some(last) = out.last().cloned() {
        out.extend(std::iter::repeat_n(last, span.padding));
    }
    out
}

/// Cancel granularity a video-upscale backend can offer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CancelGranularity {
    /// Only before a call or between vendor chunks; the in-flight call runs
    /// to completion.
    BetweenClips,
    /// The backend polls the flag per frame.
    PerFrame,
}

/// Cancel capability a backend advertises for video upscale
/// (`TASK-upscale-video-cancel`). The vendor entry is one blocking FFI call
/// with no cancel check, so it is `interruptible: false` even though the
/// honkbox-side clip driver stops between clips.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UpscaleCancelSemantics {
    /// Granularity at which the flag is observed.
    pub granularity: CancelGranularity,
    /// `true` when a cancel can stop the call before it returns.
    pub interruptible: bool,
}

impl UpscaleCancelSemantics {
    /// The vendored `upscale_video` call: cancel lands before it or between
    /// clips, never inside the blocking call.
    pub const VENDOR: Self = Self {
        granularity: CancelGranularity::BetweenClips,
        interruptible: false,
    };
    /// A backend that polls the flag per frame (the stub).
    pub const PER_FRAME: Self = Self {
        granularity: CancelGranularity::PerFrame,
        interruptible: true,
    };
}

/// Backend seam for the clip enumerator: one call per chunk-aligned clip.
pub trait VideoUpscaleBackend {
    /// Upscale one clip. The request is validated and chunk-aligned.
    fn upscale_clip(
        &self,
        request: &VideoUpscaleRequest,
        cancel: &AtomicBool,
    ) -> Result<VideoClip, VideoError>;
    /// What a cancel can interrupt for this backend.
    fn cancel_semantics(&self) -> UpscaleCancelSemantics {
        UpscaleCancelSemantics::VENDOR
    }
}

/// Upscale a whole frame sequence clip by clip. The input is split by
/// [`plan_clips`] (`SeedVR2` temporal chunks with a padded tail, `RelayVSR`
/// windows), one [`VideoUpscaleBackend::upscale_clip`] call runs per clip and
/// the results are concatenated in order with padding dropped.
///
/// Cancel semantics: the flag is checked before every clip and passed into
/// the call. The vendor call itself is one blocking FFI call with no cancel
/// check, so a cancel lands before a clip or between clips; a cancel inside
/// a clip can only be honored by a backend that polls it per frame. Any
/// cancel discards the partial result and answers [`VideoError::Cancelled`]
/// — never a short frame list.
pub fn upscale_video_chain(
    backend: &dyn VideoUpscaleBackend,
    req: &VideoUpscaleRequest,
    cancel: &AtomicBool,
    progress: &dyn Fn(u32, u32),
) -> Result<VideoClip, VideoError> {
    let valid = req.validate()?;
    if cancel.load(Ordering::Acquire) {
        return Err(VideoError::Cancelled);
    }
    let clip = match req.kind {
        VideoUpscaleKind::SeedVr2 => valid.temporal_chunk_size,
        VideoUpscaleKind::RelayVsr => valid.window_size,
    };
    let spans = plan_clips(
        req.frames.len(),
        clip,
        req.kind == VideoUpscaleKind::SeedVr2,
    );
    let total = valid.frame_count;
    let mut output: Vec<ClipFrame> = Vec::with_capacity(req.frames.len());
    let mut fps = valid.fps;
    let mut done = 0u32;
    for span in spans {
        if cancel.load(Ordering::Acquire) {
            return Err(VideoError::Cancelled);
        }
        let clip_request = VideoUpscaleRequest {
            kind: req.kind,
            frames: clip_frames(&req.frames, span),
            fps: req.fps,
            seed: req.seed,
            temporal_chunk_size: req.temporal_chunk_size,
            window_size: req.window_size,
            upscale_factor: req.upscale_factor,
        };
        let result = backend.upscale_clip(&clip_request, cancel)?;
        if result.frames.len() < span.len {
            return Err(VideoError::GenerateFailed(
                "backend returned fewer frames than the clip".into(),
            ));
        }
        fps = result.fps;
        output.extend(result.frames.into_iter().take(span.len));
        done = done.saturating_add(u32::try_from(span.len).unwrap_or(u32::MAX));
        progress(done.min(total), total);
    }
    Ok(VideoClip {
        frames: output,
        fps,
        audio: None,
        generation_info: String::new(),
    })
}

/// Latent channels of the video VAEs (`C_latent` in the VRAM formula).
pub const VIDEO_LATENT_CHANNELS: u32 = 16;

/// Activation multiplier `k` in the video-upscale VRAM estimate.
///
/// UNMEASURED: no real `SeedVR2`/`RelayVSR` run exists in this tree, so this
/// is a conservative placeholder covering `DiT` + VAE overlap, not a
/// calibration. Re-measure with one real run before treating it as exact.
pub const VIDEO_UPSCALE_ACTIVATION_K: u32 = 6;

/// Advisory VRAM estimate for one video-upscale call:
/// `weight_bytes + k * chunk_frames * (out_w / 16) * (out_h / 16) * C_latent * 4`.
///
/// The weight term is the file size of the loaded checkpoint(s); the
/// activation term scales with the vendor chunk (`SeedVR2` `temporal_chunk_size`
/// or `RelayVSR` `window_size`) and the output latent grid. Integer math only,
/// saturating at `u64::MAX`.
#[must_use]
pub fn video_upscale_vram_bytes(
    weight_bytes: u64,
    chunk_frames: u32,
    out_width: u32,
    out_height: u32,
    latent_channels: u32,
) -> u64 {
    let tiles = u64::from(out_width / 16).saturating_mul(u64::from(out_height / 16));
    let per_frame = tiles
        .saturating_mul(u64::from(latent_channels))
        .saturating_mul(4);
    let activations = u64::from(VIDEO_UPSCALE_ACTIVATION_K)
        .saturating_mul(u64::from(chunk_frames))
        .saturating_mul(per_frame);
    weight_bytes.saturating_add(activations)
}

/// `RelayVSR` pair variant: the weight term is `wan_bytes + flash_bytes` and
/// the activation term uses the reference window instead of a `SeedVR2` chunk.
#[must_use]
pub fn relay_vsr_vram_bytes(
    wan_bytes: u64,
    flash_bytes: u64,
    window_size: u32,
    out_width: u32,
    out_height: u32,
) -> u64 {
    video_upscale_vram_bytes(
        wan_bytes.saturating_add(flash_bytes),
        window_size,
        out_width,
        out_height,
        VIDEO_LATENT_CHANNELS,
    )
}

/// Deterministic nearest-neighbour backend for tests and no-weights runs.
#[derive(Debug, Default, Clone, Copy)]
pub struct StubVideoUpscaler;

impl VideoUpscaleBackend for StubVideoUpscaler {
    fn upscale_clip(
        &self,
        request: &VideoUpscaleRequest,
        cancel: &AtomicBool,
    ) -> Result<VideoClip, VideoError> {
        let valid = request.validate()?;
        if cancel.load(Ordering::Acquire) {
            return Err(VideoError::Cancelled);
        }
        let factor = valid.upscale_factor.max(1);
        let mut frames = Vec::with_capacity(request.frames.len());
        for frame in &request.frames {
            if cancel.load(Ordering::Acquire) {
                return Err(VideoError::Cancelled);
            }
            let Some(upscaled) = nearest_neighbour(frame, factor) else {
                return Err(VideoError::InvalidRequest(
                    "upscaled frame size overflow".into(),
                ));
            };
            frames.push(upscaled);
        }
        Ok(VideoClip {
            frames,
            fps: valid.fps,
            audio: None,
            generation_info: String::new(),
        })
    }

    fn cancel_semantics(&self) -> UpscaleCancelSemantics {
        UpscaleCancelSemantics::PER_FRAME
    }
}

/// Nearest-neighbour upscale of one frame. `None` when the scaled
/// dimensions overflow `u32` — unreachable through
/// [`VideoUpscaleRequest::validate`], which rejects the overflow first; the
/// `Option` keeps this helper panic- and wrap-free on its own.
fn nearest_neighbour(frame: &ClipFrame, factor: u32) -> Option<ClipFrame> {
    if factor <= 1 {
        return Some(frame.clone());
    }
    let width = frame.width.checked_mul(factor)?;
    let height = frame.height.checked_mul(factor)?;
    let mut rgba = Vec::with_capacity(width as usize * height as usize * 4);
    for y in 0..height {
        let src_y = (y / factor) as usize;
        for x in 0..width {
            let src_x = (x / factor) as usize;
            let offset = (src_y * frame.width as usize + src_x) * 4;
            rgba.extend_from_slice(&frame.rgba[offset..offset + 4]);
        }
    }
    Some(ClipFrame {
        width,
        height,
        rgba,
    })
}

/// User-supplied local weight paths for one upscaler context.
#[cfg(feature = "video")]
#[derive(Debug, Clone)]
pub struct VideoUpscaleComponents {
    /// Diffusion checkpoint (`SeedVR2` or `RelayVSR`), local file.
    pub diffusion_model: PathBuf,
    /// Standalone VAE file, local file.
    pub vae: PathBuf,
}

/// Run one video upscale over user-supplied weights. A cancel set
/// before the call answers [`VideoError::Cancelled`] without touching
/// the weights or the engine; the vendor path has no mid-call cancel
/// hook, so a cancel landing during the FFI call takes effect only
/// after it returns (the cancel ticket owns that seam).
#[cfg(feature = "video")]
pub fn upscale_video(
    components: &VideoUpscaleComponents,
    request: &VideoUpscaleRequest,
    cancel: &AtomicBool,
) -> Result<VideoClip, VideoError> {
    let valid = request.validate()?;
    if cancel.load(Ordering::Acquire) {
        return Err(VideoError::Cancelled);
    }
    for (name, path) in [
        ("diffusion_model", &components.diffusion_model),
        ("vae", &components.vae),
    ] {
        if !path.exists() {
            return Err(VideoError::InvalidRequest(format!(
                "{name} weights not found: {}",
                path.display()
            )));
        }
    }
    let frames = request
        .frames
        .iter()
        .map(|frame| diffusion_rs::api::VideoFrame {
            width: frame.width,
            height: frame.height,
            pixels: frame.rgba.clone(),
        })
        .collect();
    let output = diffusion_rs::api::upscale_video(
        &diffusion_rs::api::VideoUpscaleCtxParams {
            diffusion_model_path: components.diffusion_model.clone(),
            vae_path: components.vae.clone(),
            upscale_factor: i32::try_from(valid.upscale_factor)
                .map_err(|_| VideoError::InvalidRequest("upscale_factor out of range".into()))?,
        },
        &diffusion_rs::api::VideoUpscaleRequest {
            frames,
            fps: i32::try_from(valid.fps)
                .map_err(|_| VideoError::InvalidRequest("fps out of range".into()))?,
            seed: valid.seed,
            window_size: i32::try_from(valid.window_size)
                .map_err(|_| VideoError::InvalidRequest("window_size out of range".into()))?,
            temporal_chunk_size: i32::try_from(valid.temporal_chunk_size).map_err(|_| {
                VideoError::InvalidRequest("temporal_chunk_size out of range".into())
            })?,
        },
    )
    .map_err(|e| VideoError::GenerateFailed(e.to_string()))?;
    VideoClip::from_output(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(width: u32, height: u32) -> ClipFrame {
        ClipFrame {
            width,
            height,
            rgba: vec![0u8; (width * height * 4) as usize],
        }
    }

    fn request(kind: VideoUpscaleKind) -> VideoUpscaleRequest {
        VideoUpscaleRequest {
            kind,
            frames: vec![frame(8, 8), frame(8, 8)],
            fps: 24,
            seed: 42,
            temporal_chunk_size: None,
            window_size: None,
            upscale_factor: 0,
        }
    }

    #[test]
    fn validate_rejects_upscaled_size_overflow() {
        let mut req = request(VideoUpscaleKind::SeedVr2);
        req.upscale_factor = u32::MAX;
        let err = req
            .validate()
            .expect_err("an overflowing upscale factor must be rejected");
        assert!(
            matches!(err, VideoError::InvalidRequest(ref msg) if msg.contains("overflow")),
            "error was {err:?}"
        );
    }

    #[test]
    fn stub_upscale_rejects_oversized_factor_without_wrapping() {
        let mut req = request(VideoUpscaleKind::SeedVr2);
        req.upscale_factor = u32::MAX;
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let err = StubVideoUpscaler
            .upscale_clip(&req, &cancel)
            .expect_err("an overflowing factor must be refused, not wrapped");
        assert!(
            matches!(err, VideoError::InvalidRequest(ref msg) if msg.contains("overflow")),
            "error was {err:?}"
        );
    }

    #[test]
    fn vendor_defaults_applied() {
        let valid = request(VideoUpscaleKind::SeedVr2)
            .validate()
            .expect("valid");
        assert_eq!(valid.temporal_chunk_size, 5);
        assert_eq!(valid.window_size, 16);
        assert_eq!(valid.frame_count, 2);
    }

    #[test]
    fn unequal_frame_dims_refused() {
        let mut req = request(VideoUpscaleKind::SeedVr2);
        req.frames.push(frame(4, 8));
        let err = req.validate().expect_err("ragged");
        assert!(
            matches!(&err, VideoError::InvalidRequest(m) if m.contains("equal dimensions")),
            "{err:?}"
        );
    }

    #[test]
    fn empty_frames_refused() {
        let mut req = request(VideoUpscaleKind::SeedVr2);
        req.frames.clear();
        assert!(req.validate().is_err());
    }

    #[test]
    fn pixel_len_mismatch_refused() {
        let mut req = request(VideoUpscaleKind::SeedVr2);
        req.frames[0].rgba.truncate(10);
        assert!(req.validate().is_err());
    }

    #[test]
    fn seedvr2_chunk_rule_enforced() {
        let mut req = request(VideoUpscaleKind::SeedVr2);
        req.temporal_chunk_size = Some(6);
        assert!(req.validate().is_err(), "6 is not 1 or 4n+1");
        req.temporal_chunk_size = Some(9);
        assert!(req.validate().is_ok(), "9 = 4*2+1");
        req.temporal_chunk_size = Some(1);
        assert!(req.validate().is_ok());
    }

    #[test]
    fn relayvsr_factor_rule_enforced() {
        let mut req = request(VideoUpscaleKind::RelayVsr);
        req.upscale_factor = 3;
        assert!(req.validate().is_err());
        req.upscale_factor = 4;
        assert!(req.validate().is_ok());
        // SeedVR2 has no such restriction.
        let mut req = request(VideoUpscaleKind::SeedVr2);
        req.upscale_factor = 3;
        assert!(req.validate().is_ok());
    }

    #[test]
    #[cfg(feature = "video")]
    fn cancel_before_start_refuses_without_loading() {
        let cancel = AtomicBool::new(true);
        let components = VideoUpscaleComponents {
            diffusion_model: PathBuf::from("/nonexistent/seedvr2.gguf"),
            vae: PathBuf::from("/nonexistent/vae.gguf"),
        };
        let err = upscale_video(&components, &request(VideoUpscaleKind::SeedVr2), &cancel)
            .expect_err("cancelled");
        assert_eq!(err, VideoError::Cancelled);
    }

    #[test]
    fn plan_clips_splits_and_pads_the_seedvr2_tail() {
        assert_eq!(
            plan_clips(12, 5, true),
            vec![
                ClipSpan {
                    start: 0,
                    len: 5,
                    padding: 0
                },
                ClipSpan {
                    start: 5,
                    len: 5,
                    padding: 0
                },
                ClipSpan {
                    start: 10,
                    len: 2,
                    padding: 3
                },
            ]
        );
        assert_eq!(
            plan_clips(12, 16, false),
            vec![ClipSpan {
                start: 0,
                len: 12,
                padding: 0
            }]
        );
    }

    #[test]
    fn chain_splits_into_clips_and_concatenates() {
        let mut req = request(VideoUpscaleKind::SeedVr2);
        req.frames = (0..12)
            .map(|i| {
                let mut f = frame(4, 4);
                f.rgba.fill(u8::try_from(i).unwrap());
                f
            })
            .collect();
        req.upscale_factor = 2;
        let cancel = AtomicBool::new(false);
        let calls = std::cell::RefCell::new(Vec::new());
        let progress = |done: u32, total: u32| calls.borrow_mut().push((done, total));
        let out = upscale_video_chain(&StubVideoUpscaler, &req, &cancel, &progress).unwrap();
        assert_eq!(out.frames.len(), 12);
        assert_eq!(out.frames[0].width, 8);
        let calls = calls.into_inner();
        assert_eq!(calls, vec![(5, 12), (10, 12), (12, 12)]);
        // Frames from different clips stay distinct, proving the results were
        // concatenated rather than one clip reused.
        assert_ne!(out.frames[0].rgba, out.frames[5].rgba);
    }

    #[test]
    fn chain_cancel_between_clips_discards_partial_output() {
        let mut req = request(VideoUpscaleKind::SeedVr2);
        req.frames = (0..12).map(|_| frame(4, 4)).collect();
        let cancel = AtomicBool::new(false);
        let progress = |done: u32, _total: u32| {
            if done >= 5 {
                cancel.store(true, Ordering::Release);
            }
        };
        let err = upscale_video_chain(&StubVideoUpscaler, &req, &cancel, &progress).unwrap_err();
        assert_eq!(err, VideoError::Cancelled);
    }

    #[test]
    fn chain_uses_the_relay_window_without_padding() {
        let mut req = request(VideoUpscaleKind::RelayVsr);
        req.frames = (0..20).map(|_| frame(4, 4)).collect();
        let cancel = AtomicBool::new(false);
        let calls = std::cell::RefCell::new(Vec::new());
        let progress = |done: u32, total: u32| calls.borrow_mut().push((done, total));
        let out = upscale_video_chain(&StubVideoUpscaler, &req, &cancel, &progress).unwrap();
        assert_eq!(out.frames.len(), 20);
        let calls = calls.into_inner();
        assert!(calls.contains(&(16, 20)));
        assert_eq!(calls.last(), Some(&(20, 20)));
    }

    #[test]
    fn cancel_semantics_distinguish_vendor_from_stub() {
        let semantics = [
            UpscaleCancelSemantics::VENDOR,
            UpscaleCancelSemantics::PER_FRAME,
        ];
        assert!(!semantics[0].interruptible);
        assert_eq!(semantics[0].granularity, CancelGranularity::BetweenClips);
        assert!(semantics[1].interruptible);
        assert_eq!(StubVideoUpscaler.cancel_semantics(), semantics[1]);
    }

    #[test]
    fn vram_estimate_scales_with_chunk_and_output_grid() {
        let base = video_upscale_vram_bytes(1_000_000, 5, 512, 512, VIDEO_LATENT_CHANNELS);
        assert!(base > 1_000_000);
        let longer_chunk = video_upscale_vram_bytes(1_000_000, 9, 512, 512, VIDEO_LATENT_CHANNELS);
        assert!(longer_chunk > base);
        let double_edge = video_upscale_vram_bytes(1_000_000, 5, 1024, 1024, VIDEO_LATENT_CHANNELS);
        assert_eq!(double_edge - 1_000_000, 4 * (base - 1_000_000));
        assert_eq!(
            video_upscale_vram_bytes(u64::MAX, u32::MAX, u32::MAX, u32::MAX, u32::MAX),
            u64::MAX
        );
    }

    #[test]
    fn relay_pair_sums_both_weights() {
        let pair = relay_vsr_vram_bytes(1000, 2000, 16, 256, 256);
        let single = video_upscale_vram_bytes(3000, 16, 256, 256, VIDEO_LATENT_CHANNELS);
        assert_eq!(pair, single);
        assert!(pair > 3000);
    }
}
