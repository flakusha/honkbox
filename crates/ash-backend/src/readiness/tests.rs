use super::*;
use crate::checkpoint_family::detect;
use crate::clip_checkpoint::{SD15_CLIP, required_tensors};
use crate::sd15_keys::{REQUIRED, UNET_INPUT_WEIGHT};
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

/// One synthetic tensor: name, shape, dtype.
type Entry = (String, Vec<usize>, &'static str);

fn width(dtype: &str) -> usize {
    match dtype {
        "F32" | "I32" => 4,
        "F16" | "BF16" | "I16" => 2,
        _ => 1,
    }
}

/// Sparse safetensors file: real header, zero payload (never read).
fn header(entries: &[Entry]) -> (TempFile, CheckpointMap) {
    let mut map = serde_json::Map::new();
    let mut cursor = 0usize;
    for (key, shape, dtype) in entries {
        let bytes = shape.iter().product::<usize>() * width(dtype);
        let end = cursor + bytes;
        map.insert(
            key.clone(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [cursor, end],
            }),
        );
        cursor = end;
    }
    let header_bytes = serde_json::to_vec(&map).expect("header");
    let header_len = u64::try_from(header_bytes.len()).expect("header length");
    let mut file = header_len.to_le_bytes().to_vec();
    file.extend_from_slice(&header_bytes);
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let path = honkbox_residency::bucket_dir("ash-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-ash-readiness-{}-{}-{stamp}.safetensors",
            std::process::id(),
            TEMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
    std::fs::write(&path, file).expect("write header");
    let file = std::fs::OpenOptions::new()
        .write(true)
        .open(&path)
        .expect("reopen header");
    let file_len = 8u64
        .checked_add(header_len)
        .and_then(|len| len.checked_add(u64::try_from(cursor).ok()?))
        .expect("file length");
    file.set_len(file_len).expect("extend sparse payload");
    (
        TempFile(path.clone()),
        CheckpointMap::read(&path).expect("map"),
    )
}

/// SD 1.5 header: the UNet keys this backend implements, plus the full CLIP
/// text tower when `with_clip` is set.
fn sd15_entries(with_clip: bool) -> Vec<Entry> {
    let mut entries: Vec<Entry> = vec![(UNET_INPUT_WEIGHT.to_owned(), vec![320, 4, 3, 3], "F32")];
    entries.extend(
        REQUIRED
            .iter()
            .filter(|key| **key != UNET_INPUT_WEIGHT)
            .map(|key| ((*key).to_owned(), vec![1], "F32")),
    );
    if with_clip {
        entries.extend(
            required_tensors(SD15_CLIP)
                .into_iter()
                .map(|(key, shape)| (key, shape, "BOOL")),
        );
    }
    entries
}

/// SD 2 header: the SD 1.5 UNet marker plus the 1024-wide CLIP position
/// embedding that identifies the SD 2 text tower.
fn sd2_entries() -> Vec<Entry> {
    let (position, _) = required_tensors(SD15_CLIP)
        .into_iter()
        .find(|(key, _)| key.ends_with("embeddings.position_embedding.weight"))
        .expect("position embedding");
    vec![
        (UNET_INPUT_WEIGHT.to_owned(), vec![320, 4, 3, 3], "F32"),
        (position, vec![77, 1024], "F32"),
    ]
}

#[test]
fn sd15_marker_reports_pass_only_with_every_audited_key() {
    let (_file, map) = header(&sd15_entries(true));
    assert_eq!(detect(&map), CheckpointFamily::Sd15);
    let ready = sd15_readiness(&map);
    assert!(ready.unet.is_ready(), "{:?}", ready.unet);
    assert!(ready.clip.is_ready(), "{:?}", ready.clip);
    assert_eq!(
        ready.marker,
        "readiness: family=sd15 header=accepted keys=subset-audit-pass execution=reduced-sd15-path"
    );
}

#[test]
fn sd15_marker_is_incomplete_without_the_clip_tower() {
    let (_file, map) = header(&sd15_entries(false));
    assert_eq!(detect(&map), CheckpointFamily::Sd15);
    let ready = sd15_readiness(&map);
    assert!(ready.unet.is_ready(), "{:?}", ready.unet);
    assert!(!ready.clip.is_ready(), "{:?}", ready.clip);
    assert_eq!(
        ready.marker,
        "readiness: family=sd15 header=accepted keys=subset-audit-incomplete execution=reduced-sd15-path"
    );
}

#[test]
fn sd2_marker_never_claims_sd15_readiness() {
    let (_file, map) = header(&sd2_entries());
    assert_eq!(detect(&map), CheckpointFamily::Sd2);
    let marker = sd2_marker();
    assert_eq!(
        marker,
        "readiness: family=sd2 header=accepted keys=family-spec-required execution=blocked-spec-only"
    );
    assert!(!marker.contains("clip"), "{marker}");
    assert!(!marker.contains("subset-audit-pass"), "{marker}");
}

#[test]
fn unknown_family_is_rejected_by_name() {
    let (_file, map) = header(&[("some.other.tensor".to_owned(), vec![1], "F32")]);
    assert_eq!(detect(&map), CheckpointFamily::Unknown);
    assert_eq!(
        unsupported_family(CheckpointFamily::Unknown),
        "unsupported checkpoint family: unknown"
    );
}
