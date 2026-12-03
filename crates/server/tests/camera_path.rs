//! The camera-path preset contract corpus (TASK-camera-path-schema).
//!
//! Every fixture is an inline JSON preset — no fixture files, no shared
//! state — and every rejection asserts the NAMED code AND the field it
//! names: a gate that reports an overflowing coordinate the same way it
//! reports a bad magic has a drifted contract.

#[path = "../src/camera_path.rs"]
mod camera_path;

use crate::camera_path::{PathReject, VALIDATOR_VERSION, sidecar_json, validate_camera_path};

/// A valid preset: two keyframes at 30 fps.
fn valid() -> String {
    r#"{"magic":"honkbox.camera-path","version":1,"fps":30,"keyframes":[{"time":0.0,"position":[0.0,0.0,0.0],"lookat":[0.0,0.0,1.0]},{"time":2.5,"position":[1.0,0.0,0.0],"lookat":[0.0,0.0,1.0]}]}"#.to_owned()
}

/// Wrap keyframe JSON in an otherwise valid preset.
fn with_keyframes(keyframes: &str) -> String {
    format!(r#"{{"magic":"honkbox.camera-path","version":1,"fps":30,"keyframes":{keyframes}}}"#)
}

/// Wrap one keyframe in an otherwise valid preset.
fn with_keyframe(keyframe: &str) -> String {
    with_keyframes(&format!("[{keyframe}]"))
}

/// A valid single keyframe.
fn keyframe() -> String {
    r#"{"time":0.0,"position":[0.0,0.0,0.0],"lookat":[0.0,0.0,1.0]}"#.to_owned()
}

/// Validate a preset that must be rejected.
fn reject(preset: &str) -> PathReject {
    validate_camera_path(preset.as_bytes()).expect_err("the preset must be rejected")
}

/// Validate a preset that must be accepted.
fn accept(preset: &str) -> crate::camera_path::ValidatedPath {
    validate_camera_path(preset.as_bytes()).expect("the preset must validate")
}

#[test]
fn a_valid_preset_validates_with_its_provenance() {
    let path = accept(&valid());
    assert!((path.fps - 30.0).abs() < 1e-9, "fps was {}", path.fps);
    assert_eq!(path.keyframes.len(), 2);
    assert!(
        (path.duration_seconds - 2.5).abs() < 1e-9,
        "duration was {}",
        path.duration_seconds
    );
    // The frame count DERIVES from the timing: floor(2.5 * 30) + 1.
    assert_eq!(path.total_frames, 76);
    assert_eq!(path.sha256.len(), 64);
    assert_eq!(path.canonical_sha256.len(), 64);
}

#[test]
fn the_sidecar_records_the_validator_and_the_digests() {
    let path = accept(&valid());
    let sidecar = sidecar_json(&path);
    assert_eq!(sidecar["format"], "camera-path");
    assert_eq!(sidecar["validator_version"], VALIDATOR_VERSION);
    assert_eq!(sidecar["keyframe_count"], 2);
    assert_eq!(sidecar["total_frames"], 76);
    assert_eq!(sidecar["sha256"], path.sha256);
    assert_eq!(sidecar["canonical_sha256"], path.canonical_sha256);
}

#[test]
fn the_canonical_digest_ignores_json_formatting() {
    let plain = accept(&valid());
    let reformatted = accept(
        r#"{"keyframes":[{"lookat":[0.0,0.0,1.0],"position":[0.0,0.0,0.0],"time":0.0},{"lookat":[0.0,0.0,1.0],"position":[1.0,0.0,0.0],"time":2.500}],"fps":30.0,"version":1,"magic":"honkbox.camera-path"}"#,
    );
    assert_eq!(plain.canonical_sha256, reformatted.canonical_sha256);
    // The raw bytes still differ, so the byte digest keeps them apart.
    assert_ne!(plain.sha256, reformatted.sha256);
}

#[test]
fn a_bad_magic_is_rejected_by_name() {
    let err = reject(
        r#"{"magic":"other.path","version":1,"fps":30,"keyframes":[{"time":0.0,"position":[0.0,0.0,0.0],"lookat":[0.0,0.0,1.0]}]}"#,
    );
    assert_eq!(err.code(), "camera_path_bad_magic");
    assert!(
        err.detail().contains("honkbox.camera-path"),
        "{}",
        err.detail()
    );
}

#[test]
fn an_unsupported_version_is_rejected_by_name() {
    let err = reject(
        r#"{"magic":"honkbox.camera-path","version":2,"fps":30,"keyframes":[{"time":0.0,"position":[0.0,0.0,0.0],"lookat":[0.0,0.0,1.0]}]}"#,
    );
    assert_eq!(err.code(), "camera_path_unsupported_version");
}

#[test]
fn an_unknown_top_level_field_is_rejected_by_name() {
    let err = reject(
        r#"{"magic":"honkbox.camera-path","version":1,"fps":30,"extra":true,"keyframes":[{"time":0.0,"position":[0.0,0.0,0.0],"lookat":[0.0,0.0,1.0]}]}"#,
    );
    assert_eq!(err.code(), "camera_path_unknown_field");
    assert!(err.detail().contains("extra"), "{}", err.detail());
}

#[test]
fn an_unknown_keyframe_field_is_rejected_by_name() {
    let err = reject(&with_keyframe(
        r#"{"time":0.0,"position":[0.0,0.0,0.0],"lookat":[0.0,0.0,1.0],"tilt":0.5}"#,
    ));
    assert_eq!(err.code(), "camera_path_unknown_field");
    assert!(
        err.detail().contains("keyframes[0].tilt"),
        "{}",
        err.detail()
    );
}

#[test]
fn a_missing_time_is_rejected_by_name() {
    let err = reject(&with_keyframe(
        r#"{"position":[0.0,0.0,0.0],"lookat":[0.0,0.0,1.0]}"#,
    ));
    assert_eq!(err.code(), "camera_path_missing_field");
    assert!(
        err.detail().contains("keyframes[0].time"),
        "{}",
        err.detail()
    );
}

#[test]
fn a_missing_position_is_rejected_by_name() {
    let err = reject(&with_keyframe(r#"{"time":0.0,"lookat":[0.0,0.0,1.0]}"#));
    assert_eq!(err.code(), "camera_path_missing_field");
    assert!(
        err.detail().contains("keyframes[0].position"),
        "{}",
        err.detail()
    );
}

#[test]
fn an_overflowing_number_is_rejected_as_non_finite() {
    // `1e400` is a legal JSON literal that no f64 can hold: the contract
    // names the FIELD it overflowed instead of calling the document
    // malformed.
    let err = reject(&with_keyframe(
        r#"{"time":0.0,"position":[1e400,0.0,0.0],"lookat":[0.0,0.0,1.0]}"#,
    ));
    assert_eq!(err.code(), "camera_path_non_finite");
    assert!(
        err.detail().contains("keyframes[0].position[0]"),
        "{}",
        err.detail()
    );
}

#[test]
fn an_out_of_bounds_coordinate_is_rejected_by_name() {
    let err = reject(&with_keyframe(
        r#"{"time":0.0,"position":[2e6,0.0,0.0],"lookat":[0.0,0.0,1.0]}"#,
    ));
    assert_eq!(err.code(), "camera_path_out_of_bounds");
    assert!(
        err.detail().contains("keyframes[0].position[0]"),
        "{}",
        err.detail()
    );
}

#[test]
fn a_negative_time_is_rejected_by_name() {
    let err = reject(&with_keyframe(
        r#"{"time":-0.5,"position":[0.0,0.0,0.0],"lookat":[0.0,0.0,1.0]}"#,
    ));
    assert_eq!(err.code(), "camera_path_negative_time");
    assert!(
        err.detail().contains("keyframes[0].time"),
        "{}",
        err.detail()
    );
}

#[test]
fn a_non_monotonic_time_is_rejected_by_name() {
    let err = reject(&with_keyframes(
        r#"[{"time":1.0,"position":[0.0,0.0,0.0],"lookat":[0.0,0.0,1.0]},{"time":0.5,"position":[1.0,0.0,0.0],"lookat":[0.0,0.0,1.0]}]"#,
    ));
    assert_eq!(err.code(), "camera_path_non_monotonic_time");
    assert!(
        err.detail().contains("keyframes[1].time"),
        "{}",
        err.detail()
    );
}

#[test]
fn an_empty_path_is_rejected_by_name() {
    let err = reject(&with_keyframes("[]"));
    assert_eq!(err.code(), "camera_path_empty");
}

#[test]
fn a_wrongly_typed_field_is_rejected_by_name() {
    let err = reject(&with_keyframe(
        r#"{"time":"0.0","position":[0.0,0.0,0.0],"lookat":[0.0,0.0,1.0]}"#,
    ));
    assert_eq!(err.code(), "camera_path_wrong_type");
    assert!(
        err.detail().contains("keyframes[0].time"),
        "{}",
        err.detail()
    );
}

#[test]
fn a_short_position_vector_is_rejected_by_name() {
    let err = reject(&with_keyframe(
        r#"{"time":0.0,"position":[0.0,0.0],"lookat":[0.0,0.0,1.0]}"#,
    ));
    assert_eq!(err.code(), "camera_path_wrong_type");
    assert!(
        err.detail().contains("keyframes[0].position"),
        "{}",
        err.detail()
    );
}

#[test]
fn a_bad_frame_rate_is_rejected_by_name() {
    let err = reject(
        r#"{"magic":"honkbox.camera-path","version":1,"fps":0,"keyframes":[{"time":0.0,"position":[0.0,0.0,0.0],"lookat":[0.0,0.0,1.0]}]}"#,
    );
    assert_eq!(err.code(), "camera_path_bad_fps");
}

#[test]
fn a_document_that_is_not_an_object_is_rejected_by_name() {
    let err = reject("[1,2,3]");
    assert_eq!(err.code(), "camera_path_not_an_object");
}

#[test]
fn a_malformed_document_is_rejected_by_name() {
    let err = reject("{\"magic\":");
    assert_eq!(err.code(), "camera_path_malformed_json");
}

#[test]
fn a_missing_magic_is_rejected_by_name() {
    let err = reject(&format!(
        r#"{{"version":1,"fps":30,"keyframes":{}}}"#,
        with_keyframe(&keyframe())
    ));
    assert_eq!(err.code(), "camera_path_missing_field");
    assert!(err.detail().contains("magic"), "{}", err.detail());
}
