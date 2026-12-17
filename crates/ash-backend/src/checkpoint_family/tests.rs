use super::*;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempFile(PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn header(keys: &[&str]) -> (TempFile, CheckpointMap) {
    let shaped: Vec<_> = keys
        .iter()
        .map(|key| {
            let shape: &[usize] = if *key == SD15_MARKER {
                &[320, 4, 3, 3]
            } else if *key == CLIP_POSITION {
                &[CLIP_TOKENS, SD2_CLIP_HIDDEN]
            } else {
                &[1]
            };
            (*key, shape)
        })
        .collect();
    header_shaped(&shaped)
}

fn header_shaped(keys: &[(&str, &[usize])]) -> (TempFile, CheckpointMap) {
    let mut entries = serde_json::Map::new();
    let mut payload = Vec::new();
    for (key, shape) in keys {
        let start = payload.len();
        payload.resize(payload.len() + shape.iter().product::<usize>() * 4, 0);
        entries.insert(
            (*key).to_owned(),
            serde_json::json!({
                "dtype": "F32",
                "shape": *shape,
                "data_offsets": [start, payload.len()],
            }),
        );
    }
    let bytes = serde_json::to_vec(&entries).expect("header");
    let mut file = u64::try_from(bytes.len())
        .expect("length")
        .to_le_bytes()
        .to_vec();
    file.extend_from_slice(&bytes);
    file.extend_from_slice(&payload);
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let path = honkbox_residency::bucket_dir("ash-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-ash-family-{}-{}-{stamp}.safetensors",
            std::process::id(),
            TEMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
    std::fs::write(&path, file).expect("write checkpoint");
    (
        TempFile(path.clone()),
        CheckpointMap::read(&path).expect("map"),
    )
}

#[test]
fn detects_families_from_marker_keys() {
    let (_file, map) = header(&[SD15_MARKER]);
    assert_eq!(detect(&map), CheckpointFamily::Sd15);

    let (_file, map) = header(&[SD15_MARKER, SDXL_MARKERS[0]]);
    assert_eq!(detect(&map), CheckpointFamily::Sdxl);

    let (_file, map) = header(&[SDXL_MARKERS[3]]);
    assert_eq!(detect(&map), CheckpointFamily::Sdxl);

    let (_file, map) = header(&[]);
    assert_eq!(detect(&map), CheckpointFamily::Unknown);
}

#[test]
fn detects_sd2_by_openclip_position_width() {
    let (_file, map) = header(&[SD15_MARKER, CLIP_POSITION]);
    assert_eq!(detect(&map), CheckpointFamily::Sd2);
    assert_eq!(CheckpointFamily::Sd2.label(), "sd2");

    let (_file, map) =
        header_shaped(&[(SD15_MARKER, &[320, 4, 3, 3]), (CLIP_POSITION, &[77, 768])]);
    assert_eq!(detect(&map), CheckpointFamily::Sd15);

    let (_file, map) = header_shaped(&[
        (SD15_MARKER, &[320, 4, 3, 3]),
        (CLIP_POSITION, &[77, 1024]),
        (SDXL_MARKERS[0], &[1]),
    ]);
    assert_eq!(detect(&map), CheckpointFamily::Sdxl);
}

#[test]
fn refuses_wrong_unet_geometry_and_missing_keys() {
    for shape in [&[320, 5, 3, 3][..], &[320, 4, 1, 1][..], &[320, 4, 3][..]] {
        let (_file, map) = header_shaped(&[(SD15_MARKER, shape), (CLIP_POSITION, &[77, 1024])]);
        assert_eq!(detect(&map), CheckpointFamily::Unknown, "{shape:?}");
    }
    let (_file, map) = header_shaped(&[(CLIP_POSITION, &[77, 1024])]);
    assert_eq!(detect(&map), CheckpointFamily::Unknown);
}
