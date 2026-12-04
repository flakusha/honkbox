//! Contract tests for caption/alt-text sidecar output (`TASK-caption-alt-text-sidecar`).

#[path = "../src/caption_sidecar.rs"]
mod caption_sidecar;

use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use caption_sidecar::{
    CAPTION_SCHEMA_VERSION, CAPTION_SIDECAR_NAME, CaptionError, CaptionRequest, Captioner,
    MAX_DESCRIPTION_CHARS, StubCaptioner, bound_description, read_caption_sidecar,
    write_caption_sidecar,
};

fn unique_temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!(
        "honkbox-caption-sidecar-{label}-{}-{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

struct LongCaptioner;

impl Captioner for LongCaptioner {
    fn backend_id(&self) -> &'static str {
        "long-stub"
    }

    fn describe(&self, _req: &CaptionRequest<'_>) -> Result<String, CaptionError> {
        Ok("a".repeat(MAX_DESCRIPTION_CHARS + 100))
    }
}

#[test]
fn stub_captioner_writes_and_reads_additive_sidecar_atomically() {
    let bundle = unique_temp_dir("stub");
    let req = CaptionRequest {
        image_bytes: b"fake-png-bytes",
        prompt_hint: Some("red barn at sunrise"),
    };
    let (path, written) = write_caption_sidecar(&bundle, &StubCaptioner, &req).expect("write");
    assert_eq!(path, bundle.join(CAPTION_SIDECAR_NAME));
    assert!(!bundle.join(format!("{CAPTION_SIDECAR_NAME}.part")).exists());
    assert_eq!(written.schema_version, CAPTION_SCHEMA_VERSION);
    assert_eq!(written.backend_id, "stub-captioner");
    assert!(!written.truncated);
    assert!(written.description.contains("red barn at sunrise"));

    let loaded = read_caption_sidecar(&bundle).expect("read sidecar");
    assert_eq!(loaded, written);

    let _ = fs::remove_dir_all(&bundle);
}

#[test]
fn long_description_is_bounded_and_marked_truncated() {
    let bundle = unique_temp_dir("long");
    let req = CaptionRequest {
        image_bytes: b"img",
        prompt_hint: None,
    };
    let (_path, written) = write_caption_sidecar(&bundle, &LongCaptioner, &req).expect("write");
    assert!(written.truncated);
    assert_eq!(written.description.chars().count(), MAX_DESCRIPTION_CHARS);

    let _ = fs::remove_dir_all(&bundle);
}

#[test]
fn empty_image_and_empty_description_are_rejected() {
    let bundle = unique_temp_dir("empty");
    let err = write_caption_sidecar(
        &bundle,
        &StubCaptioner,
        &CaptionRequest {
            image_bytes: &[],
            prompt_hint: None,
        },
    )
    .expect_err("empty image must fail");
    assert_eq!(err, CaptionError::EmptyImage);
    assert!(read_caption_sidecar(&bundle).is_none());
    assert_eq!(
        bound_description("   \n\t  "),
        Err(CaptionError::EmptyDescription)
    );

    let _ = fs::remove_dir_all(&bundle);
}
