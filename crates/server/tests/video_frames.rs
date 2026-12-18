//! `FEAT-video-i2v-frames`: a generated job PNG used as the init image
//! produces a deterministic PNG frame sequence plus sidecar in the job
//! bundle; no muxing yet.
//!
//! No route, no GPU, no shared state: the bundle writer is exercised
//! directly against per-test data dirs. The `#[ignore]` live test replays
//! the same bundle shape from a real license-cleared checkpoint when the
//! crate builds with the `video` feature and `HONKBOX_VIDEO_*` names a
//! local component set.

// No lib target on this binary crate, so include the modules directly.
#[allow(dead_code)]
#[path = "../src/catalog.rs"]
mod catalog;
#[allow(dead_code)]
#[path = "../src/config.rs"]
mod config;
#[allow(dead_code)]
#[path = "../src/downloads.rs"]
mod downloads;
#[allow(dead_code)]
#[path = "../src/jobs.rs"]
mod jobs;
#[allow(dead_code)]
#[path = "../src/jobs_registry.rs"]
mod jobs_registry;
#[allow(dead_code)]
#[path = "../src/metrics.rs"]
mod metrics;

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

use honkbox_sd_core::{GeneratedImage, OutputFormat, encode_image_ref};
use jobs::video_frames::{
    FRAME_SIDECAR_NAME, OTIO_SIDECAR_NAME, VideoFramesJob, build_sidecar, decode_init_png,
    encode_frames_png, render_cpu_frames, validate_job, write_video_bundle,
};

/// One pre-cleaned data dir per test name and process.
fn tmp_data_dir(name: &str) -> PathBuf {
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-video-frames-{name}-{}",
            std::process::id()
        ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create test data dir");
    dir
}

fn gradient_init() -> (GeneratedImage, Vec<u8>) {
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

/// Job PNG in, deterministic frames plus sidecar out: every committed file
/// decodes as PNG at the requested dimensions, the sidecar records the
/// parameters, and a second render is byte-identical.
#[test]
fn full_pipeline_writes_inspectable_bundle() {
    let data_dir = tmp_data_dir("pipeline");
    let (init, png) = gradient_init();
    let back = decode_init_png(&png).expect("job PNG decodes");
    assert_eq!((back.width, back.height), (init.width, init.height));
    assert_eq!(back.rgba, init.rgba);

    let valid = validate_job(&job()).expect("bounded job");
    let live = AtomicBool::new(false);
    let frames = render_cpu_frames(&back, valid.frames, valid.seed, &live).expect("render");
    let frames_png = encode_frames_png(&frames).expect("encode");
    let sha = jobs::determinism::sha256_hex(&png);
    let sidecar = build_sidecar(&valid, &sha);

    let (dir, names) = write_video_bundle(&data_dir, &frames_png, &sidecar, &live).expect("bundle");
    assert_eq!(names.len(), 5);
    assert_eq!(names[0], "frame_00.png");
    assert_eq!(names[4], "frame_04.png");

    for name in &names {
        let bytes = std::fs::read(dir.join(name)).expect("frame committed");
        assert_eq!(&bytes[1..4], b"PNG", "{name} is a PNG");
        let decoded = image::load_from_memory(&bytes).expect("frame decodes");
        assert_eq!((decoded.width(), decoded.height()), (16, 16));
    }
    let timeline = std::fs::read(dir.join(FRAME_SIDECAR_NAME)).expect("sidecar committed");
    let value: serde_json::Value = serde_json::from_slice(&timeline).expect("sidecar JSON");
    assert_eq!(value["schema"], "honkbox.video-frames/1");
    assert_eq!(value["engine"], "cpu");
    assert_eq!(value["seed"], 7);
    assert_eq!(value["fps"], 24);
    assert_eq!(value["frame_count"], 5);
    assert_eq!(value["init_sha256"], sha);

    let (dir2, _) =
        write_video_bundle(&data_dir, &frames_png, &sidecar, &live).expect("second bundle");
    for name in &names {
        assert_eq!(
            std::fs::read(dir.join(name)).expect("first"),
            std::fs::read(dir2.join(name)).expect("second"),
            "{name} deterministic"
        );
    }
    assert_eq!(
        std::fs::read(dir.join(FRAME_SIDECAR_NAME)).expect("first sidecar"),
        std::fs::read(dir2.join(FRAME_SIDECAR_NAME)).expect("second sidecar"),
    );
    let otio = std::fs::read(dir.join(OTIO_SIDECAR_NAME)).expect("OTIO sidecar committed");
    assert_eq!(
        otio,
        std::fs::read(dir2.join(OTIO_SIDECAR_NAME)).expect("second OTIO sidecar"),
        "identical bundles emit byte-identical OTIO sidecars"
    );
    let document: serde_json::Value = serde_json::from_slice(&otio).expect("OTIO sidecar JSON");
    let clips = document["tracks"]["children"][0]["children"]
        .as_array()
        .expect("track children");
    assert_eq!(clips.len(), 5, "one clip per committed frame");
    for (index, clip) in clips.iter().enumerate() {
        assert_eq!(clip["source_range"]["start_time"]["rate"], 24.0);
        assert_eq!(
            clip["media_reference"]["target_url"],
            format!("frame_{index:02}.png"),
            "clip order matches the committed frame order"
        );
        assert_eq!(clip["source_range"]["duration"]["value"], 1);
    }
    for dir in [&dir, &dir2] {
        assert!(
            std::fs::read_dir(dir)
                .expect("list")
                .all(|entry| entry.is_ok_and(|entry| {
                    !entry.file_name().to_str().is_some_and(|name| {
                        std::path::Path::new(name)
                            .extension()
                            .is_some_and(|ext| ext.eq_ignore_ascii_case("part"))
                    })
                })),
            "no .part leftovers in {}",
            dir.display()
        );
    }
}

/// A cancelled flag commits nothing itself: no frame files, no sidecar.
#[test]
fn cancelled_pipeline_writes_no_bundle_files() {
    let data_dir = tmp_data_dir("cancelled");
    let dir = data_dir.join("jobs").join("cancelled-bundle");
    std::fs::create_dir_all(&dir).expect("scratch bundle dir");
    let cancelled = AtomicBool::new(true);
    let (_, png) = gradient_init();
    let back = decode_init_png(&png).expect("decode");
    assert!(render_cpu_frames(&back, 5, 7, &cancelled).is_err());
    let frames = render_cpu_frames(&back, 5, 7, &AtomicBool::new(false)).expect("render");
    let frames_png = encode_frames_png(&frames).expect("encode");
    let sidecar = build_sidecar(&validate_job(&job()).expect("valid"), "sha");
    assert!(
        jobs::video_frames::write_video_bundle_into(&dir, &frames_png, &sidecar, &cancelled)
            .is_err()
    );
    assert!(
        std::fs::read_dir(&dir).expect("list").next().is_none(),
        "no files committed"
    );
}

#[cfg(feature = "video")]
use honkbox_sd_core::video::{
    VideoClipRequest, VideoComponents, VideoFamily, ensure_license_cleared, generate_clip,
};

/// Live proof that a real checkpoint produces the same bundle shape.
/// `#[ignore]`: needs a license-cleared local H3/LTX component set plus the
/// operator acceptance naming its exact license id:
///
/// - `HONKBOX_VIDEO_FAMILY` — `h3` or `ltx`
/// - `HONKBOX_VIDEO_CHECKPOINT` — diffusion model path
/// - `HONKBOX_VIDEO_VAE` — optional video VAE path
/// - `HONKBOX_VIDEO_LLM` — optional LLM encoder path (e.g. H3 Qwen3-VL)
/// - `HONKBOX_VIDEO_T5` — optional T5 encoder path
/// - `HONKBOX_VIDEO_LICENSE` — operator acceptance; must equal the family
///   license id or the run refuses before any weight loads
///
/// Run: `cargo test --locked -p honkbox-server --features video
/// video_frames -- --ignored --nocapture`.
#[cfg(feature = "video")]
#[test]
#[ignore = "needs a license-cleared local H3/LTX component set; opt in with HONKBOX_VIDEO_* env"]
fn live_checkpoint_frames_land_in_bundle() {
    fn required_env(name: &str) -> String {
        std::env::var(name).unwrap_or_else(|_| {
            panic!("{name} must be set to a local path for the live video bundle spike")
        })
    }
    let family = VideoFamily::parse(&required_env("HONKBOX_VIDEO_FAMILY"))
        .expect("HONKBOX_VIDEO_FAMILY must be h3 or ltx");
    let acceptance = required_env("HONKBOX_VIDEO_LICENSE");
    ensure_license_cleared(family, &acceptance).expect("operator acceptance names the family id");
    let optional = |name: &str| std::env::var(name).ok().map(PathBuf::from);
    let components = VideoComponents {
        model: Some(PathBuf::from(required_env("HONKBOX_VIDEO_CHECKPOINT"))),
        diffusion_model: None,
        vae: optional("HONKBOX_VIDEO_VAE"),
        llm: optional("HONKBOX_VIDEO_LLM"),
        t5xxl: optional("HONKBOX_VIDEO_T5"),
        clip_l: None,
    };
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
    let valid_request = request.validate().expect("spike request is bounded");
    let live = AtomicBool::new(false);
    let clip = generate_clip(&components, &acceptance, &request, &live).expect("one clip");
    assert!(!clip.frames.is_empty(), "clip carries ordered frames");
    let frames_png: Vec<Vec<u8>> = clip
        .frames
        .iter()
        .map(|frame| {
            encode_image_ref(
                &GeneratedImage {
                    width: frame.width,
                    height: frame.height,
                    rgba: frame.rgba.clone(),
                },
                OutputFormat::Png,
                90,
            )
            .expect("live frame PNG")
        })
        .collect();
    for png in &frames_png {
        assert_eq!(&png[1..4], b"PNG");
    }
    let job = VideoFramesJob {
        prompt: request.prompt.clone(),
        seed: request.seed,
        fps: valid_request.fps,
        width: valid_request.width,
        height: valid_request.height,
        frames: u32::try_from(frames_png.len()).expect("frame count fits"),
        checkpoint: Some(acceptance.clone()),
    };
    let valid = validate_job(&job).expect("live job is bounded");
    let data_dir = tmp_data_dir("live");
    let (dir, names) = write_video_bundle(
        &data_dir,
        &frames_png,
        &build_sidecar(&valid, &acceptance),
        &live,
    )
    .expect("live bundle");
    assert_eq!(names.len(), frames_png.len());
    assert!(dir.join(FRAME_SIDECAR_NAME).exists());
}
