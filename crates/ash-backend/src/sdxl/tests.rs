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

fn full_entries() -> Vec<(String, Vec<usize>)> {
    let mut entries: Vec<(String, Vec<usize>)> = SHAPE_KEYS
        .iter()
        .chain(CLIP_L_KEYS.iter())
        .chain(CLIP_G_KEYS.iter())
        .map(|(key, shape)| ((*key).to_owned(), shape.to_vec()))
        .collect();
    for (prefix, expected) in [(CLIP_L, CLIP_L_COUNT), (CLIP_G, CLIP_G_COUNT)] {
        let mut pad = 0;
        while entries
            .iter()
            .filter(|(key, _)| key.starts_with(prefix))
            .count()
            < expected
        {
            entries.push((format!("{prefix}pad.{pad:04}"), vec![1]));
            pad += 1;
        }
    }
    entries
}

/// Sparse `BOOL` payload: shapes match the real checkpoint, but the weight
/// bytes are zeros (only the header is inspected).
///
/// `BOOL` is one byte wide, so a tensor spans exactly `product(shape)`
/// bytes; the ranges are contiguous from offset 0, and the file length is
/// `8 + header_len + payload_len` — the 8-byte length prefix included —
/// as the safetensors reader requires.
fn fixture(entries: &[(String, Vec<usize>)]) -> TempFile {
    const DTYPE: &str = "BOOL";
    const DTYPE_WIDTH: usize = 1;

    let mut header = serde_json::Map::new();
    let mut cursor = 0usize;
    for (key, shape) in entries {
        let bytes = shape
            .iter()
            .copied()
            .product::<usize>()
            .checked_mul(DTYPE_WIDTH)
            .expect("tensor byte length");
        let end = cursor + bytes;
        header.insert(
            key.clone(),
            serde_json::json!({
                "dtype": DTYPE,
                "shape": shape,
                "data_offsets": [cursor, end],
            }),
        );
        cursor = end;
    }
    let payload_len = cursor;
    let header_bytes = serde_json::to_vec(&header).expect("header");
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
            "honkbox-ash-sdxl-{}-{}-{stamp}.safetensors",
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
        .and_then(|len| len.checked_add(u64::try_from(payload_len).ok()?))
        .expect("file length");
    file.set_len(file_len).expect("extend sparse payload");
    TempFile(path)
}

#[test]
fn full_header_is_ready_with_expected_shapes() {
    let path = fixture(&full_entries());
    let (shapes, ready) = inspect_sdxl_checkpoint(&path.0).expect("inspect");
    assert_eq!(
        shapes,
        SdxlShapes {
            latent_channels: 4,
            entry_kernel: 3,
            timestep_dim: 320,
            timestep_hidden: 1280,
            timestep_channels: 1280,
            label_emb_in: 2816,
            context_dim: 2048,
            vae_entry_in: 4,
            vae_entry_out: 512,
            vae_exit_in: 128,
            vae_exit_out: 3,
        }
    );
    assert!(ready.unet_ready, "{:?}", ready.unet_missing);
    assert!(ready.clip_ready, "{:?}", ready.clip_missing);
    assert_eq!(ready.unet_missing, Vec::<String>::new());
    assert_eq!(ready.clip_missing, Vec::<String>::new());
}

#[test]
fn readiness_marker_is_inspection_only() {
    let path = fixture(&full_entries());
    let (_, ready) = inspect_sdxl_checkpoint(&path.0).expect("inspect");
    assert_eq!(
        crate::readiness::sdxl_marker(&ready),
        "readiness: family=sdxl header=accepted keys=subset-audit-pass execution=inspection-only"
    );
}

#[test]
fn missing_unet_key_is_a_named_error() {
    let mut entries = full_entries();
    entries.retain(|(key, _)| key.as_str() != UNET_ENTRY);
    let path = fixture(&entries);
    match inspect_sdxl_checkpoint(&path.0) {
        Err(SdError::Backend(message)) => {
            assert!(message.contains(UNET_ENTRY), "{message}");
        }
        other => panic!("expected named backend error, got {other:?}"),
    }
}

#[test]
fn missing_clip_g_key_reports_not_ready() {
    let mut entries = full_entries();
    entries.retain(|(key, _)| key.as_str() != CLIP_G_KEYS[0].0);
    let path = fixture(&entries);
    let (_, ready) = inspect_sdxl_checkpoint(&path.0).expect("inspect");
    assert!(ready.unet_ready);
    assert!(!ready.clip_ready);
    assert!(
        ready
            .clip_missing
            .iter()
            .any(|m| m.contains(CLIP_G_KEYS[0].0))
    );
    assert_eq!(
        crate::readiness::sdxl_marker(&ready),
        "readiness: family=sdxl header=accepted keys=subset-audit-incomplete execution=inspection-only"
    );
}

#[test]
fn wrong_label_emb_shape_fails() {
    let mut entries = full_entries();
    for (key, shape) in &mut entries {
        if key.as_str() == LABEL_EMB {
            *shape = vec![1280, 2817];
        }
    }
    let path = fixture(&entries);
    match inspect_sdxl_checkpoint(&path.0) {
        Err(SdError::Backend(message)) => {
            assert!(message.contains(LABEL_EMB), "{message}");
            assert!(message.contains("expected"), "{message}");
        }
        other => panic!("expected shape error, got {other:?}"),
    }
}
