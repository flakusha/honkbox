use std::sync::atomic::{AtomicU64, Ordering};

use super::*;

static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

fn temp_data_dir(tag: &str) -> PathBuf {
    let dir = honkbox_residency::bucket_dir("registry-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-presets-{tag}-{}-{}",
            std::process::id(),
            NEXT_DIR.fetch_add(1, Ordering::Relaxed)
        ));
    std::fs::create_dir_all(dir.join("models/presets")).expect("preset parent dir");
    dir
}

fn write_manifest(dir: &Path, body: &str) {
    std::fs::write(preset_manifest_path(dir), body).expect("manifest write");
}

#[test]
fn valid_manifest_loads_sorted_and_missing_is_none() {
    let dir = temp_data_dir("valid");
    assert_eq!(load_presets(&dir).expect("missing manifest"), None);
    write_manifest(
        &dir,
        r#"{"schema_version":1,"presets":[
            {"id":"z","version":2,"style_prompt":"cinematic"},
            {"id":"a","version":1,"negative_prompt":"blur"}
        ]}"#,
    );
    let manifest = load_presets(&dir)
        .expect("valid manifest")
        .expect("manifest present");
    assert_eq!(manifest.schema_version, PRESET_SCHEMA_VERSION);
    assert_eq!(
        manifest
            .presets
            .iter()
            .map(|preset| preset.id.as_str())
            .collect::<Vec<_>>(),
        vec!["a", "z"]
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn malformed_manifests_are_named() {
    let cases = [
        (
            r#"{"schema_version":9,"presets":[]}"#,
            PresetLoadError::UnsupportedSchema { found: 9 },
        ),
        (
            r#"{"schema_version":1,"presets":[{"id":"x","version":1}]}"#,
            PresetLoadError::InvalidPreset {
                reason: "preset \"x\" has neither negative_prompt nor style_prompt".to_owned(),
            },
        ),
        (
            r#"{"schema_version":1,"presets":[
                {"id":"x","version":1,"style_prompt":"a"},
                {"id":"x","version":2,"style_prompt":"b"}
            ]}"#,
            PresetLoadError::DuplicateId { id: "x".to_owned() },
        ),
    ];
    for (index, (body, expected)) in cases.iter().enumerate() {
        let dir = temp_data_dir(&format!("bad-{index}"));
        write_manifest(&dir, body);
        assert_eq!(load_presets(&dir).expect_err("named error"), *expected);
        std::fs::remove_dir_all(&dir).ok();
    }
}
