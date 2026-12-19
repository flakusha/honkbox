//! Deterministic `timeline.otio` sidecar (TASK-otio-sidecar).
//!
//! The emitter lives in `src/timeline_otio.rs` (declared under `jobs`, emitted
//! by the frame-sequence bundle writer in `src/jobs/video_frames.rs`). These
//! tests pin the interchange promise: identical bundles give byte-identical
//! sidecars, every media reference is bundle-relative, flat bundle
//! `frame_NN.png` references and nested relative media paths stay
//! bundle-relative, multi-frame clip durations are preserved, and a
//! third-party reader recovers clip order, paths, rate and duration from the
//! sidecar alone — with no wall-clock or host metadata anywhere.
//!
//! Resource contract: in-memory fixtures only; no files, no temp dirs, no
//! ports, no shared state.

#[path = "../src/timeline_otio.rs"]
mod timeline_otio;

use serde_json::Value;
use timeline_otio::{
    OtioClip, OtioError, OtioTimeline, frame_sequence_timeline, timeline_otio_json,
};

fn two_clip_timeline() -> OtioTimeline {
    OtioTimeline {
        name: "honkbox-frames".to_owned(),
        fps: 24.0,
        clips: vec![
            OtioClip {
                name: "frame_00".to_owned(),
                media_path: "frame_00.png".to_owned(),
                start_frame: 0,
                frame_count: 1,
            },
            OtioClip {
                name: "frame_01".to_owned(),
                media_path: "frame_01.png".to_owned(),
                start_frame: 1,
                frame_count: 1,
            },
        ],
    }
}

/// Two runs of the same job emit byte-identical sidecars with one trailing
/// newline and no wall-clock fields.
#[test]
fn identical_bundles_emit_byte_identical_sidecars() {
    let first = timeline_otio_json(&two_clip_timeline()).expect("valid timeline");
    let second = timeline_otio_json(&two_clip_timeline()).expect("valid timeline");
    assert_eq!(first, second, "deterministic bytes for identical bundles");
    assert!(
        first.ends_with("}\n"),
        "one trailing newline, no extra framing"
    );
    assert!(!first.ends_with("\n\n"), "no blank-line padding");
    for forbidden in [
        "Date",
        "date",
        "timestamp",
        "host",
        "localhost",
        "127.0.0.1",
        "/tmp",
        "/home",
    ] {
        assert!(
            !first.contains(forbidden),
            "no wall-clock/host metadata: {forbidden}"
        );
    }
}

/// A third-party reader recovers order, relative paths, rate and duration
/// from the sidecar without reading any other file.
#[test]
fn sidecar_carries_order_paths_rate_and_duration() {
    let bytes = timeline_otio_json(&two_clip_timeline()).expect("valid timeline");
    let document: Value = serde_json::from_str(&bytes).expect("sidecar is JSON");
    assert_eq!(document["OTIO_SCHEMA"], "Timeline.1");
    assert_eq!(document["name"], "honkbox-frames");
    let clips = document["tracks"]["children"][0]["children"]
        .as_array()
        .expect("track children");
    assert_eq!(clips.len(), 2, "clip order is the bundle order");
    assert_eq!(clips[0]["name"], "frame_00");
    assert_eq!(clips[1]["name"], "frame_01");
    assert_eq!(clips[0]["media_reference"]["target_url"], "frame_00.png");
    assert_eq!(clips[1]["media_reference"]["target_url"], "frame_01.png");
    assert_eq!(clips[0]["media_reference"]["OTIO_SCHEMA"], "External.1");
    for (clip, duration) in [(0, 1), (1, 1)] {
        let range = &clips[clip]["source_range"];
        assert_eq!(range["OTIO_SCHEMA"], "TimeRange.1");
        assert_eq!(range["start_time"]["rate"], 24.0);
        assert_eq!(range["duration"]["value"], duration);
        assert_eq!(
            clips[clip]["media_reference"]["available_range"]["duration"]["value"],
            duration
        );
    }
    assert!(
        !bytes.contains("b64_json") && !bytes.contains("\"bytes\""),
        "no media bytes in the sidecar, only references"
    );
}

/// Nested relative media paths and multi-frame clip durations stay intact
/// (the general emitter contract, beyond the flat 1-frame bundle shape).
#[test]
fn nested_paths_and_multi_frame_durations_are_preserved() {
    let timeline = OtioTimeline {
        name: "honkbox-shots".to_owned(),
        fps: 24.0,
        clips: vec![
            OtioClip {
                name: "shot-a".to_owned(),
                media_path: "shots/a/frame_00001.png".to_owned(),
                start_frame: 0,
                frame_count: 48,
            },
            OtioClip {
                name: "shot-b".to_owned(),
                media_path: "shots/b/frame_00049.png".to_owned(),
                start_frame: 48,
                frame_count: 24,
            },
        ],
    };
    let bytes = timeline_otio_json(&timeline).expect("valid timeline");
    let document: Value = serde_json::from_str(&bytes).expect("sidecar is JSON");
    let clips = document["tracks"]["children"][0]["children"]
        .as_array()
        .expect("track children");
    assert_eq!(clips.len(), 2, "clip order is the timeline order");
    assert_eq!(clips[0]["name"], "shot-a");
    assert_eq!(clips[1]["name"], "shot-b");
    assert_eq!(
        clips[0]["media_reference"]["target_url"],
        "shots/a/frame_00001.png"
    );
    assert_eq!(
        clips[1]["media_reference"]["target_url"],
        "shots/b/frame_00049.png"
    );
    for (clip, start, duration) in [(0, 0, 48), (1, 48, 24)] {
        let range = &clips[clip]["source_range"];
        assert_eq!(range["start_time"]["rate"], 24.0);
        assert_eq!(range["start_time"]["value"], start);
        assert_eq!(range["duration"]["value"], duration);
        assert_eq!(
            clips[clip]["media_reference"]["available_range"]["duration"]["value"],
            duration
        );
    }
}

/// Absolute paths, parent escapes and backslashes are rejected by name.
#[test]
fn non_relative_paths_are_rejected() {
    for path in ["/abs/frame.png", "../escape.png", "frames\\win.png", ""] {
        let mut timeline = two_clip_timeline();
        timeline.clips[0].media_path = path.to_owned();
        match timeline_otio_json(&timeline) {
            Err(OtioError::NonRelativePath { index, .. } | OtioError::EmptyPath { index }) => {
                assert_eq!(index, 0);
            }
            other => panic!("expected a path rejection for {path:?}, got {other:?}"),
        }
    }
}

/// Unnamed timelines, clipless timelines, unusable rates and empty clips
/// are rejected before any bytes are emitted.
#[test]
fn malformed_timelines_are_rejected() {
    let mut timeline = two_clip_timeline();
    timeline.name.clear();
    assert_eq!(timeline_otio_json(&timeline), Err(OtioError::EmptyTimeline));

    let mut timeline = two_clip_timeline();
    timeline.clips.clear();
    assert_eq!(timeline_otio_json(&timeline), Err(OtioError::EmptyTimeline));

    for fps in [0.0, -24.0, f64::NAN, f64::INFINITY] {
        let mut timeline = two_clip_timeline();
        timeline.fps = fps;
        assert_eq!(
            timeline_otio_json(&timeline),
            Err(OtioError::InvalidFps),
            "fps {fps} is unusable"
        );
    }

    let mut timeline = two_clip_timeline();
    timeline.clips[1].frame_count = 0;
    assert_eq!(
        timeline_otio_json(&timeline),
        Err(OtioError::EmptyFrames { index: 1 })
    );

    let mut timeline = two_clip_timeline();
    timeline.clips[1].name.clear();
    assert_eq!(
        timeline_otio_json(&timeline),
        Err(OtioError::EmptyClipName { index: 1 })
    );
}

/// A frame-sequence bundle maps to one ordered clip per committed frame:
/// the same bundle always emits the same bytes, and a reader recovers
/// order, relative paths, rate and total duration from the sidecar alone.
#[test]
fn frame_sequence_bundle_maps_to_deterministic_timeline() {
    let frames: Vec<String> = (0..5)
        .map(|index| format!("frame_{index:02}.png"))
        .collect();
    let first = timeline_otio_json(&frame_sequence_timeline(24, &frames)).expect("valid");
    let second = timeline_otio_json(&frame_sequence_timeline(24, &frames)).expect("valid");
    assert_eq!(
        first, second,
        "identical bundles give byte-identical sidecars"
    );
    let document: Value = serde_json::from_str(&first).expect("sidecar is JSON");
    let clips = document["tracks"]["children"][0]["children"]
        .as_array()
        .expect("track children");
    assert_eq!(clips.len(), frames.len(), "one clip per frame");
    let mut total_frames = 0.0;
    for (index, clip) in clips.iter().enumerate() {
        assert_eq!(clip["media_reference"]["target_url"], frames[index]);
        assert_eq!(clip["source_range"]["start_time"]["rate"], 24.0);
        assert_eq!(
            clip["source_range"]["start_time"]["value"],
            u64::try_from(index).expect("fits")
        );
        assert_eq!(clip["source_range"]["duration"]["value"], 1);
        total_frames += clip["source_range"]["duration"]["value"]
            .as_f64()
            .expect("duration number");
    }
    assert_eq!(
        total_frames, 5.0,
        "duration is the frame total over the rate"
    );
}

/// Frame-sequence clip names follow the committed frame-file convention
/// (`frame_NN`), and each clip name is the stem of its bundle-relative media
/// path, so a consumer can join a clip to its media file by name.
#[test]
fn frame_sequence_clip_names_match_committed_frame_files() {
    let frames: Vec<String> = (0..3)
        .map(|index| format!("frame_{index:02}.png"))
        .collect();
    let bytes = timeline_otio_json(&frame_sequence_timeline(24, &frames)).expect("valid");
    let document: Value = serde_json::from_str(&bytes).expect("sidecar is JSON");
    let clips = document["tracks"]["children"][0]["children"]
        .as_array()
        .expect("track children");
    let names: Vec<&str> = clips
        .iter()
        .map(|clip| clip["name"].as_str().expect("clip name"))
        .collect();
    assert_eq!(names, ["frame_00", "frame_01", "frame_02"]);
    for (index, clip) in clips.iter().enumerate() {
        let expected_frame = &frames[index];
        assert_eq!(
            clip["media_reference"]["target_url"], *expected_frame,
            "clip {index} points at the committed frame file"
        );
        let stem = std::path::Path::new(expected_frame)
            .file_stem()
            .and_then(|stem| stem.to_str())
            .expect("frame stem");
        assert_eq!(clip["name"], stem, "clip name matches its media stem");
    }
}
