//! Video job class (`TASK-video-job-class`): bounded caps, a VRAM estimate,
//! a TTL, cooperative preemption, and the bounded frame-sequence output shape.
//!
//! The caps are the sd-core video contract (`honkbox_sd_core::video`); this
//! module adds the *class* policy around it: what the registry, the metrics
//! label set and the bundle writer enforce. Pure functions only, so the whole
//! class is unit-testable without weights, GPU or HTTP.

//! Staged contract: the video route tickets (`FEAT-video-i2v-frames`,
//! `TASK-video-comfy-spike`) land the first callers; unit tests pin the
//! surface meanwhile.
#![allow(dead_code)]

use std::time::{Duration, SystemTime};

use honkbox_sd_core::video::{MAX_VIDEO_FRAMES, MIN_VIDEO_FRAMES};

use super::state::JobKind;

/// Video bundles expire after a day; the global 7-day GC owns eviction and
/// the route layer enforces this TTL per bundle (see `video_bundle_expired`).
pub const VIDEO_JOB_TTL: Duration = Duration::from_hours(24);

/// Peak working-set multiple over raw frame bytes in
/// [`estimate_video_vram_bytes`]. Provisional: calibrate from one real run
/// (epic U3) and pin the measured factor here.
pub const VIDEO_VRAM_WORKING_SET_FACTOR: u64 = 4;

/// Peak VRAM bytes for one clip: resident weights plus frame working set.
/// `weight_bytes` is the summed size of the components actually staged
/// (diffusion + VAE + encoders), never a catalog claim.
#[must_use]
pub fn estimate_video_vram_bytes(weight_bytes: u64, frames: u32, width: u32, height: u32) -> u64 {
    let pixels = u64::from(width).saturating_mul(u64::from(height));
    let raw = pixels.saturating_mul(4).saturating_mul(u64::from(frames));
    weight_bytes.saturating_add(raw.saturating_mul(VIDEO_VRAM_WORKING_SET_FACTOR))
}

/// `true` once the bundle's TTL has elapsed. A modification time in the
/// future (clock skew) counts as fresh, never as expired.
#[must_use]
pub fn video_bundle_expired(mtime: SystemTime, now: SystemTime) -> bool {
    now.duration_since(mtime)
        .is_ok_and(|age| age >= VIDEO_JOB_TTL)
}

/// A running video job yields the heavy-inference lease to these interactive
/// modalities at frame boundaries; batch/background kinds wait for the lease.
#[must_use]
pub const fn yields_to(kind: JobKind) -> bool {
    matches!(kind, JobKind::Chat | JobKind::Images | JobKind::Synthesize)
}

/// Cancel honesty for the route layer: a video job stops at frame boundaries
/// only. Register it `interruptible` (the token IS marked and the frame loop
/// stops), but while a native FFI call is in flight the work runs to
/// completion — the route must report `interruptible: false` then. Native
/// mid-call cancel arrives with `TASK-sd-ffi-cancel` for video.
pub const fn interruptible_between_frames() -> bool {
    true
}

/// See [`interruptible_between_frames`]: `false` until native cancel lands.
pub const fn interruptible_during_ffi() -> bool {
    false
}

/// Bounded frame-sequence output shape for `<data_dir>/jobs/<ulid>/`.
/// Frames are `frame_00.png` … in generation order; `timeline.json` records
/// fps, dimensions, seed and parameters; `audio.wav` exists only for
/// sound-bearing clips.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VideoBundleLayout {
    /// Ordered frame file names (`frame_00.png` first).
    pub frames: Vec<String>,
    /// Sidecar file name.
    pub timeline: &'static str,
    /// Audio track file name, when the clip carries audio.
    pub audio: Option<&'static str>,
}

/// Frame-sequence shape for `frame_count` frames. `None` for an empty or
/// over-cap request — the writer refuses instead of truncating.
#[must_use]
pub fn layout_for(frame_count: u32, has_audio: bool) -> Option<VideoBundleLayout> {
    if !(MIN_VIDEO_FRAMES..=MAX_VIDEO_FRAMES).contains(&frame_count) {
        return None;
    }
    let frames = (0..frame_count)
        .map(|i| format!("frame_{i:02}.png"))
        .collect();
    Some(VideoBundleLayout {
        frames,
        timeline: "timeline.json",
        audio: has_audio.then_some("audio.wav"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use honkbox_sd_core::video::{MAX_VIDEO_EDGE, MAX_VIDEO_FPS};

    // Caps pin: fail the test build (not just a test run) if the sd-core
    // contract moves under the class. The label itself travels through the
    // runtime registry (see the video roundtrip test in tests.rs).
    const _: () = {
        assert!(MAX_VIDEO_FRAMES == 97);
        assert!(MAX_VIDEO_FPS == 30);
        assert!(MAX_VIDEO_EDGE >= 512);
        assert!(MIN_VIDEO_FRAMES <= MAX_VIDEO_FRAMES);
    };

    #[test]
    fn caps_come_from_the_sd_core_contract() {
        assert!(layout_for(MAX_VIDEO_FRAMES, false).is_some());
        assert!(layout_for(MAX_VIDEO_FRAMES + 1, false).is_none());
    }

    #[test]
    fn vram_estimate_scales_with_frame_bytes() {
        // 320x192 RGBA x 33 frames x factor 4, no weights staged.
        assert_eq!(estimate_video_vram_bytes(0, 33, 320, 192), 32_440_320);
        let weights = 2_500_000_000;
        assert_eq!(
            estimate_video_vram_bytes(weights, 33, 320, 192),
            weights + 32_440_320
        );
    }

    #[test]
    fn ttl_expires_after_a_day() {
        let now = SystemTime::now();
        let fresh = now - Duration::from_secs(60);
        let stale = now - VIDEO_JOB_TTL - Duration::from_secs(1);
        let skewed = now + Duration::from_secs(60);
        assert!(!video_bundle_expired(fresh, now));
        assert!(video_bundle_expired(stale, now));
        assert!(!video_bundle_expired(skewed, now));
    }

    #[test]
    fn video_yields_to_interactive_modalities_only() {
        assert!(yields_to(JobKind::Chat));
        assert!(yields_to(JobKind::Images));
        assert!(yields_to(JobKind::Synthesize));
        assert!(!yields_to(JobKind::Blender));
        assert!(!yields_to(JobKind::Command));
        assert!(!yields_to(JobKind::ComfyUiWorkflow));
        assert!(!yields_to(JobKind::Video));
    }

    #[test]
    fn cancel_honesty_matches_the_two_phases() {
        assert!(interruptible_between_frames());
        assert!(!interruptible_during_ffi());
    }

    #[test]
    fn layout_is_bounded_and_ordered() {
        let layout = layout_for(97, false).expect("cap is accepted");
        assert_eq!(layout.frames.len(), 97);
        assert_eq!(layout.frames[0], "frame_00.png");
        assert_eq!(layout.frames[96], "frame_96.png");
        assert_eq!(layout.timeline, "timeline.json");
        assert_eq!(layout.audio, None);
        let sounded = layout_for(5, true).expect("minimum is accepted");
        assert_eq!(sounded.audio, Some("audio.wav"));
        assert_eq!(layout_for(98, false), None);
        assert_eq!(layout_for(4, false), None);
        assert_eq!(layout_for(0, false), None);
    }
}
