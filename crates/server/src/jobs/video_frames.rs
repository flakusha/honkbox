//! Image-to-video PNG frame sequence bundles (`FEAT-video-i2v-frames`).
//!
//! Renders a deterministic frame sequence from a generated job PNG used as
//! the init image (via `honkbox_sd_core::video_cpu`) and commits it into a
//! job bundle as `frame_00.png` … plus `timeline.json` (the render
//! parameters) and `timeline.otio` (the interchange timeline: clip order,
//! relative artifact paths, frame rate, duration). No container muxer: the
//! content route serves `frame_*.png`, `timeline.json` and `timeline.otio`
//! by plain name like any other bundle file.
//!
//! Every file lands via [`super::write_atomic`] (`<name>.part` + fsync +
//! rename) with the sidecar committed last, so a crash never leaves a
//! half-written bundle that looks complete. The sidecar carries no
//! timestamps: two renders of the same request are byte-identical.

//! Staged contract: the video routes land the first callers; unit plus
//! bundle tests pin the surface meanwhile.
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use honkbox_sd_core::video::{MAX_VIDEO_EDGE, MAX_VIDEO_FPS, MAX_VIDEO_FRAMES, MIN_VIDEO_FRAMES};
use honkbox_sd_core::video_cpu::cpu_frame_sequence;
use honkbox_sd_core::{GeneratedImage, OutputFormat, encode_image_ref};

#[cfg(test)]
use super::determinism::sha256_hex;
use super::media_manifest::MAX_BUNDLE_BYTES;
use super::timeline_otio::{frame_sequence_timeline, timeline_otio_json};
use super::write_atomic;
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
        timeline: FRAME_SIDECAR_NAME,
        audio: has_audio.then_some("audio.wav"),
    })
}

/// Sidecar file name: the frame parameters every bundle carries.
pub const FRAME_SIDECAR_NAME: &str = "timeline.json";

/// OTIO interchange sidecar: clip order, relative paths, rate and duration.
pub const OTIO_SIDECAR_NAME: &str = "timeline.otio";

/// One image-to-video render request: a generated job PNG plus the frame
/// parameters. Width/height/frames are capped; fps follows the sd-core
/// video contract.
pub struct VideoFramesJob {
    /// Prompt the init image was generated from (recorded verbatim).
    pub prompt: String,
    /// Seed for the deterministic frame interpolation.
    pub seed: u64,
    /// Frames per second recorded in the sidecar (no muxing yet).
    pub fps: u32,
    /// Frame width in pixels (the init image is used as-is).
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Requested frame count.
    pub frames: u32,
    /// Checkpoint slug that produced the init image, if known.
    pub checkpoint: Option<String>,
}

/// A [`VideoFramesJob`] whose bounds were checked.
pub struct ValidatedFramesJob {
    /// Prompt the init image was generated from (recorded verbatim).
    pub prompt: String,
    /// Seed for the deterministic frame interpolation.
    pub seed: u64,
    /// Frames per second recorded in the sidecar.
    pub fps: u32,
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Requested frame count.
    pub frames: u32,
    /// Checkpoint slug that produced the init image, if known.
    pub checkpoint: Option<String>,
}

/// Check the job bounds. Rejects instead of truncating.
pub fn validate_job(job: &VideoFramesJob) -> Result<ValidatedFramesJob, String> {
    if !(MIN_VIDEO_FRAMES..=MAX_VIDEO_FRAMES).contains(&job.frames) {
        return Err(format!(
            "video frames {} outside {}..={}",
            job.frames, MIN_VIDEO_FRAMES, MAX_VIDEO_FRAMES
        ));
    }
    if job.width == 0 || job.width > MAX_VIDEO_EDGE {
        return Err(format!(
            "video width {} outside 1..={}",
            job.width, MAX_VIDEO_EDGE
        ));
    }
    if job.height == 0 || job.height > MAX_VIDEO_EDGE {
        return Err(format!(
            "video height {} outside 1..={}",
            job.height, MAX_VIDEO_EDGE
        ));
    }
    if job.fps == 0 || job.fps > MAX_VIDEO_FPS {
        return Err(format!(
            "video fps {} outside 1..={}",
            job.fps, MAX_VIDEO_FPS
        ));
    }
    Ok(ValidatedFramesJob {
        prompt: job.prompt.clone(),
        seed: job.seed,
        fps: job.fps,
        width: job.width,
        height: job.height,
        frames: job.frames,
        checkpoint: job.checkpoint.clone(),
    })
}

/// Decode a generated job PNG into the init image. Any image format the
/// `image` crate reads is accepted; the RGBA8 pixels are what the frame
/// renderer consumes.
pub fn decode_init_png(bytes: &[u8]) -> Result<GeneratedImage, String> {
    let decoded =
        image::load_from_memory(bytes).map_err(|e| format!("init image undecodable: {e}"))?;
    let rgba = decoded.to_rgba8();
    let (width, height) = (rgba.width(), rgba.height());
    if width == 0 || width > MAX_VIDEO_EDGE || height == 0 || height > MAX_VIDEO_EDGE {
        return Err(format!(
            "init image {width}x{height} outside 1..={MAX_VIDEO_EDGE}"
        ));
    }
    Ok(GeneratedImage {
        width,
        height,
        rgba: rgba.into_raw(),
    })
}

/// Render the deterministic CPU frame sequence. A cancelled flag answers
/// before any work starts; the render itself is synchronous and bounded
/// (at most `MAX_VIDEO_FRAMES` frames), so the flag is re-checked at every
/// bundle commit point instead.
pub fn render_cpu_frames(
    init: &GeneratedImage,
    frames: u32,
    seed: u64,
    cancel: &AtomicBool,
) -> Result<Vec<GeneratedImage>, String> {
    if cancel.load(Ordering::Relaxed) {
        return Err("video frame render cancelled".to_owned());
    }
    Ok(cpu_frame_sequence(init, frames, seed))
}

/// Encode rendered frames as PNG bytes, in order.
pub fn encode_frames_png(frames: &[GeneratedImage]) -> Result<Vec<Vec<u8>>, String> {
    frames
        .iter()
        .map(|frame| {
            encode_image_ref(frame, OutputFormat::Png, 90)
                .map_err(|e| format!("frame PNG encode failed: {e}"))
        })
        .collect()
}

/// The `timeline.json` sidecar: every parameter needed to re-derive the
/// sequence, plus the init image digest. Fully deterministic: no
/// timestamps, no ULIDs, no host paths.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct FrameSidecar {
    /// Sidecar schema id.
    pub schema: String,
    /// Renderer that produced the frames (`cpu` until a video model lands).
    pub engine: String,
    /// Prompt the init image was generated from.
    pub prompt: String,
    /// Interpolation seed.
    pub seed: u64,
    /// Checkpoint slug behind the init image, if known.
    pub checkpoint: Option<String>,
    /// Recorded frames per second (no muxer consumes it yet).
    pub fps: u32,
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Requested frame count.
    pub requested_frames: u32,
    /// Frames actually committed.
    pub frame_count: u32,
    /// Lowercase sha256 of the init PNG bytes.
    pub init_sha256: String,
}

/// Build the sidecar for a validated job and its init digest.
#[must_use]
pub fn build_sidecar(job: &ValidatedFramesJob, init_sha256: &str) -> FrameSidecar {
    FrameSidecar {
        schema: "honkbox.video-frames/1".to_owned(),
        engine: "cpu".to_owned(),
        prompt: job.prompt.clone(),
        seed: job.seed,
        checkpoint: job.checkpoint.clone(),
        fps: job.fps,
        width: job.width,
        height: job.height,
        requested_frames: job.frames,
        frame_count: job.frames,
        init_sha256: init_sha256.to_owned(),
    }
}

/// Serialize the sidecar deterministically (struct field order).
pub fn sidecar_json(sidecar: &FrameSidecar) -> Result<Vec<u8>, String> {
    serde_json::to_vec_pretty(sidecar).map_err(|e| format!("sidecar encode failed: {e}"))
}

/// Serialize both bundle sidecars: the frame parameters and the OTIO
/// interchange timeline for the committed frame order.
fn bundle_sidecars(
    layout: &VideoBundleLayout,
    sidecar: &FrameSidecar,
) -> Result<(Vec<u8>, Vec<u8>), String> {
    let sidecar_bytes = sidecar_json(sidecar)?;
    let otio_bytes = timeline_otio_json(&frame_sequence_timeline(sidecar.fps, &layout.frames))
        .map_err(|e| format!("timeline sidecar encode failed: {e}"))?
        .into_bytes();
    Ok((sidecar_bytes, otio_bytes))
}

/// Commit frames plus both sidecars into an existing bundle `dir`. Names
/// come from the video job class shape; `timeline.json` and then
/// `timeline.otio` commit last. The total is capped like image bundles:
/// over-cap is rejected, never truncated.
pub fn write_video_bundle_into(
    dir: &Path,
    frames_png: &[Vec<u8>],
    sidecar: &FrameSidecar,
    cancel: &AtomicBool,
) -> Result<Vec<String>, String> {
    let count =
        u32::try_from(frames_png.len()).map_err(|_| "frame count outside u32 range".to_owned())?;
    let layout = layout_for(count, false).ok_or_else(|| {
        format!("video frames {count} outside {MIN_VIDEO_FRAMES}..={MAX_VIDEO_FRAMES}")
    })?;
    let (sidecar_bytes, otio_bytes) = bundle_sidecars(&layout, sidecar)?;
    let mut total = sidecar_bytes.len() as u64 + otio_bytes.len() as u64;
    for png in frames_png {
        total = total
            .checked_add(png.len() as u64)
            .ok_or_else(|| "video bundle byte total overflow".to_owned())?;
    }
    if total > MAX_BUNDLE_BYTES {
        return Err(format!(
            "video bundle ({total} bytes) exceeds cap of {MAX_BUNDLE_BYTES} bytes — rejected, not truncated"
        ));
    }
    for (name, png) in layout.frames.iter().zip(frames_png) {
        if cancel.load(Ordering::Relaxed) {
            return Err("video bundle commit cancelled".to_owned());
        }
        write_atomic(dir, name, png)?;
    }
    if cancel.load(Ordering::Relaxed) {
        return Err("video bundle commit cancelled".to_owned());
    }
    write_atomic(dir, FRAME_SIDECAR_NAME, &sidecar_bytes)?;
    write_atomic(dir, OTIO_SIDECAR_NAME, &otio_bytes)?;
    Ok(layout.frames)
}

/// Create `<data_dir>/jobs/<ulid>/` and commit the sequence there.
/// Returns the bundle dir and the committed frame names in order.
pub fn write_video_bundle(
    data_dir: &Path,
    frames_png: &[Vec<u8>],
    sidecar: &FrameSidecar,
    cancel: &AtomicBool,
) -> Result<(PathBuf, Vec<String>), String> {
    let dir = data_dir.join("jobs").join(ulid::Ulid::new().to_string());
    std::fs::create_dir_all(&dir)
        .map_err(|e| format!("cannot create video bundle dir {}: {e}", dir.display()))?;
    let names = write_video_bundle_into(&dir, frames_png, sidecar, cancel)?;
    Ok((dir, names))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn job() -> VideoFramesJob {
        VideoFramesJob {
            prompt: "a lantern".to_owned(),
            seed: 7,
            fps: 24,
            width: 16,
            height: 16,
            frames: 5,
            checkpoint: Some("stub".to_owned()),
        }
    }

    fn gradient_png() -> (GeneratedImage, Vec<u8>) {
        let rgba = (0..16u8)
            .flat_map(|y| {
                (0..16u8).flat_map(move |x| [x.wrapping_mul(16), y.wrapping_mul(16), 128, 255])
            })
            .collect();
        let init = GeneratedImage {
            width: 16,
            height: 16,
            rgba,
        };
        let png = encode_image_ref(&init, OutputFormat::Png, 90).expect("gradient PNG");
        (init, png)
    }

    #[test]
    fn job_bounds_reject_instead_of_truncating() {
        assert!(validate_job(&job()).is_ok());
        for frames in [0, 4, 98] {
            let mut bad = job();
            bad.frames = frames;
            assert!(validate_job(&bad).is_err(), "frames {frames}");
        }
        for edge in [0, 2049] {
            let mut bad = job();
            bad.width = edge;
            assert!(validate_job(&bad).is_err(), "width {edge}");
            let mut bad = job();
            bad.height = edge;
            assert!(validate_job(&bad).is_err(), "height {edge}");
        }
        for fps in [0, 31] {
            let mut bad = job();
            bad.fps = fps;
            assert!(validate_job(&bad).is_err(), "fps {fps}");
        }
    }

    #[test]
    fn init_png_roundtrips_through_decode() {
        let (init, png) = gradient_png();
        let back = decode_init_png(&png).expect("decode");
        assert_eq!((back.width, back.height), (init.width, init.height));
        assert_eq!(back.rgba, init.rgba);
        assert!(decode_init_png(b"not an image").is_err());
    }

    #[test]
    fn cpu_render_is_deterministic_and_shaped() {
        let live = AtomicBool::new(false);
        let (init, _) = gradient_png();
        let first = render_cpu_frames(&init, 5, 11, &live).expect("render");
        let second = render_cpu_frames(&init, 5, 11, &live).expect("render");
        assert_eq!(first.len(), 5);
        let first_png = encode_frames_png(&first).expect("encode");
        let second_png = encode_frames_png(&second).expect("encode");
        assert_eq!(first_png, second_png);
        for png in &first_png {
            assert_eq!(&png[1..4], b"PNG");
        }
    }

    #[test]
    fn preset_cancel_aborts_render_and_commit() {
        let cancelled = AtomicBool::new(true);
        let (init, _) = gradient_png();
        assert!(render_cpu_frames(&init, 5, 11, &cancelled).is_err());
        let png = encode_frames_png(std::slice::from_ref(&init)).expect("encode");
        let sidecar = build_sidecar(&validate_job(&job()).expect("valid"), "sha");
        let dir = honkbox_residency::scratch_dir("video-frames").expect("scratch");
        assert!(
            write_video_bundle_into(&dir, &png, &sidecar, &cancelled).is_err(),
            "cancelled commit writes nothing itself"
        );
    }

    #[test]
    fn sidecar_is_deterministic_and_complete() {
        let valid = validate_job(&job()).expect("valid");
        let sha = sha256_hex(b"init-png-bytes");
        let first = sidecar_json(&build_sidecar(&valid, &sha)).expect("sidecar");
        let second = sidecar_json(&build_sidecar(&valid, &sha)).expect("sidecar");
        assert_eq!(first, second);
        let parsed: serde_json::Value = serde_json::from_slice(&first).expect("JSON");
        assert_eq!(parsed["schema"], "honkbox.video-frames/1");
        assert_eq!(parsed["engine"], "cpu");
        assert_eq!(parsed["seed"], 7);
        assert_eq!(parsed["fps"], 24);
        assert_eq!(parsed["requested_frames"], 5);
        assert_eq!(parsed["frame_count"], 5);
        assert_eq!(parsed["checkpoint"], "stub");
        assert_eq!(parsed["init_sha256"], sha);
    }

    #[test]
    fn bundle_names_follow_the_class_shape() {
        let live = AtomicBool::new(false);
        let (init, _) = gradient_png();
        let frames = render_cpu_frames(&init, 5, 11, &live).expect("render");
        let png = encode_frames_png(&frames).expect("encode");
        let sidecar = build_sidecar(&validate_job(&job()).expect("valid"), "sha");
        let dir = honkbox_residency::scratch_dir("video-frames").expect("scratch");
        let names = write_video_bundle_into(&dir, &png, &sidecar, &live).expect("bundle");
        assert_eq!(names.len(), 5);
        assert_eq!(names[0], "frame_00.png");
        assert_eq!(names[4], "frame_04.png");
        for name in &names {
            assert!(dir.join(name).exists(), "{name} committed");
        }
        assert!(dir.join(FRAME_SIDECAR_NAME).exists());
        assert!(dir.join(OTIO_SIDECAR_NAME).exists());
        assert!(
            std::fs::read_dir(&dir).expect("list").all(|entry| {
                entry.is_ok_and(|entry| {
                    !entry.file_name().to_str().is_some_and(|name| {
                        Path::new(name)
                            .extension()
                            .is_some_and(|ext| ext.eq_ignore_ascii_case("part"))
                    })
                })
            }),
            "no .part leftovers"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn empty_sequence_is_refused() {
        let live = AtomicBool::new(false);
        let dir = honkbox_residency::scratch_dir("video-frames").expect("scratch");
        let sidecar = build_sidecar(&validate_job(&job()).expect("valid"), "sha");
        assert!(write_video_bundle_into(&dir, &[], &sidecar, &live).is_err());
    }
}
