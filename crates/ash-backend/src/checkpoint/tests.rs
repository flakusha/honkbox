use super::*;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Owns one unique temp file; removal happens on every exit path.
struct TempFile(std::path::PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

impl std::ops::Deref for TempFile {
    type Target = std::path::PathBuf;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

fn checkpoint(entries: &serde_json::Value, payload: &[u8]) -> TempFile {
    let header = serde_json::to_vec(entries).expect("header");
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let path = honkbox_residency::bucket_dir("ash-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-ash-map-{}-{}-{stamp}.safetensors",
            std::process::id(),
            TEMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
    let mut bytes = u64::try_from(header.len())
        .expect("len")
        .to_le_bytes()
        .to_vec();
    bytes.extend_from_slice(&header);
    bytes.extend_from_slice(payload);
    std::fs::write(&path, bytes).expect("write checkpoint");
    TempFile(path)
}

fn two_tensor_header() -> serde_json::Value {
    serde_json::json!({
        "__metadata__": { "format": "pt" },
        "weight": { "dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16] },
        "bias": { "dtype": "F16", "shape": [2], "data_offsets": [16, 20] }
    })
}

#[test]
fn reads_tensor_map_and_payload() {
    let payload = [
        1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
    ];
    let path = checkpoint(&two_tensor_header(), &payload);
    let map = CheckpointMap::read(&path).expect("map");
    assert_eq!(map.len(), 2);
    assert_eq!(map.get("__metadata__"), None);
    let weight = map.get("weight").expect("weight");
    assert_eq!(
        (weight.dtype.as_str(), weight.shape.as_slice()),
        ("F32", &[2usize, 2][..])
    );
    assert_eq!((weight.offset, weight.byte_len), (0, 16));
    assert_eq!(
        map.read_tensor(&path, "weight").expect("bytes"),
        payload[..16]
    );
    assert_eq!(
        map.read_tensor(&path, "bias").expect("bytes"),
        payload[16..]
    );
    assert!(map.read_tensor(&path, "missing").is_err());
}

#[test]
fn maps_diffusers_spec_names_to_original_checkpoint_names() {
    assert_eq!(
        sd15_original_key("conv_in.weight").as_ref(),
        "model.diffusion_model.input_blocks.0.0.weight"
    );
    assert_eq!(
        sd15_original_key("down_blocks.0.resnets.0.norm1.weight").as_ref(),
        "model.diffusion_model.input_blocks.1.0.in_layers.0.weight"
    );
    assert_eq!(
        sd15_original_key("up_blocks.1.upsamplers.0.conv.weight").as_ref(),
        "model.diffusion_model.output_blocks.5.2.conv.weight"
    );
    assert_eq!(
        sd15_original_key("decoder.conv_norm_out.weight").as_ref(),
        "first_stage_model.decoder.norm_out.weight"
    );
}

#[test]
fn rejects_bad_header_and_ranges() {
    let empty = checkpoint(&serde_json::json!({}), b"");
    let map = CheckpointMap::read(&empty).expect("empty map");
    assert_eq!(map.len(), 0);

    let overlapping = serde_json::json!({
        "a": { "dtype": "F32", "shape": [2], "data_offsets": [0, 8] },
        "b": { "dtype": "F32", "shape": [2], "data_offsets": [4, 12] }
    });
    let path = checkpoint(&overlapping, &[0u8; 12]);
    assert!(CheckpointMap::read(&path).is_err());

    let unknown = serde_json::json!({
        "a": { "dtype": "F128", "shape": [2], "data_offsets": [0, 8] }
    });
    let path = checkpoint(&unknown, &[0u8; 8]);
    assert!(CheckpointMap::read(&path).is_err());
}
