//! `TASK-video-ffi-spike` live proof (opt-in, never CI).
//!
//! Needs a license-cleared local H3 or LTX component set plus the operator
//! acceptance naming its exact community license id:
//!
//! - `HONKBOX_VIDEO_FAMILY` — `h3` or `ltx`
//! - `HONKBOX_VIDEO_CHECKPOINT` — diffusion model path (or single-file model)
//! - `HONKBOX_VIDEO_VAE` — optional video VAE path
//! - `HONKBOX_VIDEO_LLM` — optional LLM encoder path (e.g. H3 Qwen3-VL)
//! - `HONKBOX_VIDEO_T5` — optional T5 encoder path
//! - `HONKBOX_VIDEO_LICENSE` — operator acceptance; must equal the family
//!   license id or the run refuses before any weight loads
//! - `HONKBOX_VIDEO_OUT_DIR` — optional evidence dir (default: per-run temp)
//!
//! Run: `cargo test --locked -p honkbox-sd-core --features video
//! video_ffi_spike -- --ignored --nocapture`. A missing variable fails
//! loudly naming exactly what is missing — never a silent skip. No model
//! is downloaded, bundled or cached by this test.

#![cfg(feature = "video")]

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

use honkbox_sd_core::video::{
    VideoClipRequest, VideoComponents, VideoFamily, ensure_license_cleared, generate_clip,
    probe_support,
};

fn required_env(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| {
        panic!("{name} must be set to a local path for the live video spike (no CI downloads)")
    })
}

fn optional_env(name: &str) -> Option<PathBuf> {
    std::env::var(name).ok().map(PathBuf::from)
}

/// Live support probe plus one short low-resolution clip on the current pin.
/// `#[ignore]` — needs the operator-supplied local component set above.
#[test]
#[ignore = "needs a license-cleared local H3/LTX component set; opt in with HONKBOX_VIDEO_* env"]
fn video_ffi_spike() {
    let family = VideoFamily::parse(&required_env("HONKBOX_VIDEO_FAMILY"))
        .expect("HONKBOX_VIDEO_FAMILY must be h3 or ltx");
    let acceptance = required_env("HONKBOX_VIDEO_LICENSE");
    ensure_license_cleared(family, &acceptance)
        .expect("operator acceptance must name the family license id");
    let components = VideoComponents {
        model: Some(PathBuf::from(required_env("HONKBOX_VIDEO_CHECKPOINT"))),
        diffusion_model: None,
        vae: optional_env("HONKBOX_VIDEO_VAE"),
        llm: optional_env("HONKBOX_VIDEO_LLM"),
        t5xxl: optional_env("HONKBOX_VIDEO_T5"),
        clip_l: None,
    };
    let support = probe_support(&components).expect("video support probe");
    println!(
        "video support: {} version: {}",
        support.supported, support.version
    );
    assert!(support.supported, "context must support video generation");
    let request = VideoClipRequest {
        family,
        prompt: "a lantern glowing on still water".to_owned(),
        negative_prompt: String::new(),
        width: 320,
        height: 192,
        frames: 33,
        fps: 24,
        seed: 7,
        steps: 4,
        cfg: 7.0,
    };
    let valid = request.validate().expect("spike request is bounded");
    let cancel = AtomicBool::new(false);
    let started = std::time::Instant::now();
    let clip = generate_clip(&components, &acceptance, &request, &cancel).expect("one clip");
    let elapsed = started.elapsed();
    assert!(!clip.frames.is_empty(), "clip must carry ordered frames");
    let first = &clip.frames[0];
    assert!(
        clip.frames
            .iter()
            .all(|f| f.width == first.width && f.height == first.height)
    );
    println!(
        "clip: {} frames {}x{} fps {} audio {} elapsed {:.1}s info {}",
        clip.frames.len(),
        first.width,
        first.height,
        clip.fps,
        clip.audio.as_ref().map_or("absent".to_owned(), |a| format!(
            "{} Hz {}ch {} samples",
            a.sample_rate,
            a.channels,
            a.samples.len()
        )),
        elapsed.as_secs_f32(),
        clip.generation_info.chars().take(160).collect::<String>(),
    );
    let out_dir = std::env::var("HONKBOX_VIDEO_OUT_DIR").map_or_else(
        |_| {
            honkbox_residency::bucket_dir("sd-core-tests")
                .expect("tmp bucket")
                .join(format!(
                    "honkbox-video-spike-{}-{}",
                    std::process::id(),
                    std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map_or(0, |d| d.as_nanos()),
                ))
        },
        PathBuf::from,
    );
    let prompt = request.prompt.clone();
    let paths = clip
        .write_evidence(&out_dir, &valid, &prompt)
        .expect("evidence");
    println!(
        "evidence: {} frames timeline {} audio {}",
        paths.frames.len(),
        paths.timeline.display(),
        paths
            .audio
            .as_ref()
            .map_or("absent".into(), |p| p.display().to_string()),
    );
    assert_eq!(paths.frames.len(), clip.frames.len());
}
