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

fn checkpoint(keys: &[(String, String)]) -> (TempFile, CheckpointMap) {
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for (_, key) in keys {
        let start = payload.len();
        payload.extend_from_slice(&0.5_f32.to_le_bytes());
        let end = payload.len();
        header.insert(
            key.clone(),
            serde_json::json!({
                "dtype": "F32",
                "shape": [1],
                "data_offsets": [start, end],
            }),
        );
    }
    let header_bytes = serde_json::to_vec(&header).expect("header");
    let mut bytes = u64::try_from(header_bytes.len())
        .expect("header length")
        .to_le_bytes()
        .to_vec();
    bytes.extend_from_slice(&header_bytes);
    bytes.extend_from_slice(&payload);
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let path = honkbox_residency::bucket_dir("ash-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-ash-model-spec-{}-{}-{stamp}.safetensors",
            std::process::id(),
            TEMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
    std::fs::write(&path, &bytes).expect("write checkpoint");
    (
        TempFile(path.clone()),
        CheckpointMap::read(&path).expect("map"),
    )
}

#[test]
fn reduced_spec_declares_executed_topology_and_required_keys() {
    assert_eq!(SD15_REDUCED.down_levels.len(), 3);
    for level in SD15_REDUCED.down_levels {
        assert_eq!(level.resnets.len(), 1);
        assert!(level.downsample.is_some());
    }
    assert_eq!(SD15_REDUCED.mid_level.resnets.len(), 2);
    assert_eq!(SD15_REDUCED.projections.len(), 2);
    // Real SD1.5 attn2 to_q/to_k/to_v are bias-less: the spec must not
    // declare (hence validate must not require) those bias tensors.
    assert_eq!(SD15_REDUCED.cross.qb, None);
    assert_eq!(SD15_REDUCED.cross.kb, None);
    assert_eq!(SD15_REDUCED.cross.vb, None);
    let keys = tensor_keys(&SD15_REDUCED);
    for key in [
        "down_blocks.0.resnets.0.emb_layers.1.bias",
        "input_blocks.4.0.skip_connection.weight",
        "middle_block.1.transformer_blocks.0.attn2.to_out.0.weight",
        "output_blocks.10.0.skip_connection.weight",
        "time_embedding.linear_2.bias",
        "decoder.conv_out.bias",
    ] {
        assert!(
            keys.iter().any(|(_, declared)| declared == key),
            "missing {key}"
        );
    }
}

#[test]
fn validate_reports_missing_tensor_role_and_key() {
    let mut keys = tensor_keys(&SD15_REDUCED);
    let (_file, map) = checkpoint(&keys);
    assert!(validate(&SD15_REDUCED, &map).is_ok());

    keys.retain(|(_, key)| key != "time_embedding.linear_2.bias");
    let (_file, map) = checkpoint(&keys);
    match validate(&SD15_REDUCED, &map) {
        Err(SpecError::Missing { role, key }) => {
            assert_eq!(role, "timestep linear 2");
            assert_eq!(key, "time_embedding.linear_2.bias");
        }
        Ok(()) => panic!("missing tensor accepted"),
    }
}

#[test]
fn validate_accepts_single_file_prefixed_keys() {
    let keys: Vec<_> = tensor_keys(&SD15_REDUCED)
        .into_iter()
        .map(|(role, key)| {
            let prefix = if key.starts_with("decoder.") {
                "first_stage_model."
            } else {
                "model.diffusion_model."
            };
            (role, format!("{prefix}{key}"))
        })
        .collect();
    let (_file, map) = checkpoint(&keys);
    assert!(validate(&SD15_REDUCED, &map).is_ok());
    assert!(map.get("conv_in.weight").is_none());
}

#[test]
fn sd2_base_spec_declares_source_cited_geometry() {
    assert_eq!(SD2_BASE_REDUCED.family, "sd2-base-reduced");
    assert_eq!(SD2_BASE_CHANNELS, [320, 640, 1280, 1280]);
    assert_eq!(SD2_BASE_CONTEXT_DIM, 1024);
    assert_eq!(SD2_BASE_CLIP_TOKENS, 77);
    assert_eq!(SD2_BASE_CLIP_VOCAB, 49408);
    assert_eq!(SD2_BASE_CLIP_HIDDEN, 1024);
    assert_eq!(SD2_BASE_CLIP_LAYERS, 23);
    assert_eq!(SD2_BASE_CLIP_HEADS, 16);
    assert_eq!(SD2_BASE_PREDICTION, "epsilon");
    assert_eq!(
        SD2_BASE_TEXT_KEYS[1],
        "cond_stage_model.transformer.text_model.embeddings.position_embedding.weight"
    );
    let keys = tensor_keys(&SD2_BASE_REDUCED);
    assert_eq!(keys.len(), tensor_keys(&SD15_REDUCED).len());
    assert!(keys.iter().all(|(_, key)| !key.contains("label_emb")));
}

#[test]
fn sd2_base_validation_names_declared_tensor_and_key() {
    let mut keys = tensor_keys(&SD2_BASE_REDUCED);
    let (_file, map) = checkpoint(&keys);
    assert!(validate(&SD2_BASE_REDUCED, &map).is_ok());

    keys.retain(|(_, key)| key != "conv_out.bias");
    let (_file, map) = checkpoint(&keys);
    match validate(&SD2_BASE_REDUCED, &map) {
        Err(SpecError::Missing { role, key }) => {
            assert_eq!(role, "output conv");
            assert_eq!(key, "conv_out.bias");
        }
        Ok(()) => panic!("missing SD2 tensor accepted"),
    }
}
