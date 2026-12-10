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
#[cfg(feature = "video")]
use std::sync::atomic::AtomicBool;
#[cfg(feature = "video")]
use std::sync::atomic::Ordering;

#[cfg(feature = "video")]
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
        // SeedVR2 chunks are 1 or 4n+1 independent temporal chunks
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
                "RelayVSR upscale_factor must be 0 (engine default), 2, or 4".into(),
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
    #[cfg(feature = "video")]
    use std::sync::atomic::AtomicBool;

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
}
