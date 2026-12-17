use super::*;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[test]
fn layer_keys_match_single_file_layout() {
    assert_eq!(
        name("layers.0.self_attn.q_proj.weight"),
        "cond_stage_model.transformer.text_model.encoder.layers.0.self_attn.q_proj.weight"
    );
    assert_eq!(
        name("embeddings.token_embedding.weight"),
        "cond_stage_model.transformer.text_model.embeddings.token_embedding.weight"
    );
}

/// Owns one unique temp file; removal happens on every exit path.
struct TempFile(PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn fixture(omit: Option<&str>) -> (TempFile, CheckpointMap) {
    let geometry = ClipGeometry {
        vocab: 3,
        tokens: 2,
        dim: 2,
        ffn_hidden: 3,
        layers: 1,
        heads: 1,
    };
    let mut weights: Vec<(String, Vec<usize>)> = vec![
        (name("embeddings.token_embedding.weight"), vec![3, 2]),
        (name("embeddings.position_embedding.weight"), vec![2, 2]),
    ];
    for index in 0..geometry.layers {
        for kind in ["q", "k", "v", "out"] {
            weights.push((
                name(&format!("layers.{index}.self_attn.{kind}_proj.weight")),
                vec![2, 2],
            ));
            weights.push((
                name(&format!("layers.{index}.self_attn.{kind}_proj.bias")),
                vec![2],
            ));
        }
        weights.push((name(&format!("layers.{index}.mlp.fc1.weight")), vec![3, 2]));
        weights.push((name(&format!("layers.{index}.mlp.fc1.bias")), vec![3]));
        weights.push((name(&format!("layers.{index}.mlp.fc2.weight")), vec![2, 3]));
        weights.push((name(&format!("layers.{index}.mlp.fc2.bias")), vec![2]));
        for number in 1..=2 {
            for field in ["weight", "bias"] {
                weights.push((
                    name(&format!("layers.{index}.layer_norm{number}.{field}")),
                    vec![2],
                ));
            }
        }
    }
    weights.push((name("final_layer_norm.weight"), vec![2]));
    weights.push((name("final_layer_norm.bias"), vec![2]));
    weights.retain(|(key, _)| Some(key.as_str()) != omit);
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for (key, shape) in weights {
        let count: usize = shape.iter().product();
        let start = payload.len();
        for index in 0..count {
            let value = f32::from(u8::try_from(index % 9).expect("0..9")) * 0.1;
            payload.extend_from_slice(&value.to_le_bytes());
        }
        header.insert(
            key,
            serde_json::json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [start, payload.len()],
            }),
        );
    }
    let header_bytes = serde_json::to_vec(&header).expect("header");
    let mut bytes = u64::try_from(header_bytes.len())
        .expect("length")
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
            "honkbox-ash-clip-{}-{}-{stamp}.safetensors",
            std::process::id(),
            TEMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
    std::fs::write(&path, bytes).expect("write checkpoint");
    let map = CheckpointMap::read(&path).expect("map");
    (TempFile(path), map)
}

fn geometry() -> ClipGeometry {
    ClipGeometry {
        vocab: 3,
        tokens: 2,
        dim: 2,
        ffn_hidden: 3,
        layers: 1,
        heads: 1,
    }
}

#[test]
fn loads_and_transposes_checkpoint_matrices() {
    let (file, map) = fixture(None);
    let tensors = ClipTensors::load(&map, &file.0, geometry(), 1e-5).expect("load");
    let weights = tensors.weights();
    assert_eq!(weights.layers.len(), 1);
    assert_eq!(weights.ffn_hidden, 3);
    assert_eq!(weights.token_table.len(), 6);
    assert_eq!(weights.position_table.len(), 4);
    let layer = &weights.layers[0];
    assert_eq!(layer.wq.len(), 4);
    assert_eq!(layer.w1.len(), 6);
    assert_eq!(layer.w2.len(), 6);
    // fc1 checkpoint is [3,2] filled 0.0,0.1,...; local [2,3] is its
    // transpose: [0.0,0.2,0.4, 0.1,0.3,0.5].
    assert_eq!(layer.w1[1], 0.2);
    assert_eq!(layer.w1[2], 0.4);
    assert_eq!(weights.final_norm_gamma, tensors.final_norm_gain);
    assert_eq!(weights.final_norm_beta, tensors.final_norm_bias);
    assert_eq!(weights.final_norm_eps, 1e-5);
}

#[test]
fn audit_checks_required_clip_tensors() {
    let (file, map) = fixture(None);
    assert!(audit(&map, geometry()).is_ready());
    drop(file);

    let omitted = name("layers.0.self_attn.q_proj.weight");
    let (file, map) = fixture(Some(&omitted));
    let report = audit(&map, geometry());
    assert!(!report.is_ready());
    assert!(report.missing.contains(&omitted));
    drop(file);
}

#[test]
fn reports_missing_tensors_and_bad_geometry() {
    let missing = name("layers.0.self_attn.q_proj.weight");
    let (file, map) = fixture(Some(&missing));
    assert!(ClipTensors::load(&map, &file.0, geometry(), 1e-5).is_err());
    let mut bad = geometry();
    bad.dim = 0;
    assert!(ClipTensors::load(&map, &file.0, bad, 1e-5).is_err());
}
