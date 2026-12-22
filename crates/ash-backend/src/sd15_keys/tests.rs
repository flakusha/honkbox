use super::*;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn checkpoint(
    entries: &[(&str, &str, Vec<usize>)],
    payload: &[u8],
) -> (std::path::PathBuf, CheckpointMap) {
    let mut header = serde_json::Map::new();
    let mut cursor = 0usize;
    for (name, dtype, shape) in entries {
        let elements = shape.iter().product::<usize>();
        let width = match *dtype {
            "F32" => 4,
            "F64" => 8,
            _ => panic!("test dtype"),
        };
        let end = cursor + elements * width;
        header.insert(
            (*name).to_owned(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [cursor, end],
            }),
        );
        cursor = end;
    }
    let header_bytes = serde_json::to_vec(&header).expect("header");
    let mut bytes = u64::try_from(header_bytes.len())
        .expect("length")
        .to_le_bytes()
        .to_vec();
    bytes.extend_from_slice(&header_bytes);
    bytes.extend_from_slice(payload);
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let path = honkbox_residency::bucket_dir("ash-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-ash-sd15-{}-{}-{stamp}.safetensors",
            std::process::id(),
            TEMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
    std::fs::write(&path, bytes).expect("write checkpoint");
    let map = CheckpointMap::read(&path).expect("map");
    (path, map)
}

#[test]
fn audit_reports_missing_and_unconvertible() {
    let entries: Vec<_> = REQUIRED
        .iter()
        .map(|name| (*name, "F32", vec![2usize, 2]))
        .collect();
    let payload_len = REQUIRED.len() * 4 * size_of::<f32>();
    let (path, map) = checkpoint(&entries, &vec![0u8; payload_len]);
    let report = audit(&map);
    assert!(report.is_ready(), "{report:?}");
    std::fs::remove_file(path).expect("cleanup");

    let (path, map) = checkpoint(&[], &[]);
    let report = audit(&map);
    assert_eq!(report.missing.len(), REQUIRED.len());
    assert!(!report.is_ready());
    std::fs::remove_file(path).expect("cleanup");

    let mut one_f64: Vec<_> = REQUIRED
        .iter()
        .map(|name| (*name, "F32", vec![2usize, 2]))
        .collect();
    one_f64[0].1 = "F64";
    let payload_len =
        REQUIRED.len() * 4 * size_of::<f32>() + 4 * (size_of::<f64>() - size_of::<f32>());
    let (path, map) = checkpoint(&one_f64, &vec![0u8; payload_len]);
    let report = audit(&map);
    assert_eq!(report.unconvertible, vec![REQUIRED[0]]);
    assert!(!report.is_ready());
    std::fs::remove_file(path).expect("cleanup");
}

#[test]
fn fused_kv_stacks_key_before_value() {
    let mut payload = Vec::new();
    for value in [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0] {
        payload.extend_from_slice(&value.to_le_bytes());
    }
    let entries = [
        (CROSS_ATTN_K, "F32", vec![2usize, 2]),
        (CROSS_ATTN_V, "F32", vec![2usize, 2]),
    ];
    let (path, map) = checkpoint(&entries, &payload);
    let fused = load_fused_kv(&map, &path, CROSS_ATTN_K, CROSS_ATTN_V, 2).expect("fused kv");
    assert_eq!(fused, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    assert!(load_fused_kv(&map, &path, CROSS_ATTN_K, CROSS_ATTN_V, 3).is_err());
    std::fs::remove_file(path).expect("cleanup");
}

#[test]
fn optional_bias_zero_when_absent_and_loaded_when_present() {
    // Real SD 1.5 layout: attn2 to_q/to_k/to_v biases absent (wave D
    // header dump of DreamShaper8_LCM: 0/16 bias keys for each).
    let (path, map) = checkpoint(&[], &[]);
    let zeros = load_optional_bias(&map, &path, CROSS_ATTN_Q_BIAS, &[4]).expect("absent q bias");
    assert_eq!(zeros, vec![0.0; 4]);
    let stacked = load_fused_kv_bias(&map, &path, CROSS_ATTN_K_BIAS, CROSS_ATTN_V_BIAS, 4)
        .expect("absent kv biases");
    assert_eq!(stacked, vec![0.0; 8]);
    std::fs::remove_file(path).expect("cleanup");

    // Present biases still load with exact values, and still shape-check.
    let mut payload = Vec::new();
    for value in 1_u8..=9 {
        payload.extend_from_slice(&f32::from(value).to_le_bytes());
    }
    let entries = [
        (CROSS_ATTN_Q_BIAS, "F32", vec![3usize]),
        (CROSS_ATTN_K_BIAS, "F32", vec![3usize]),
        (CROSS_ATTN_V_BIAS, "F32", vec![3usize]),
    ];
    let (path, map) = checkpoint(&entries, &payload);
    assert_eq!(
        load_optional_bias(&map, &path, CROSS_ATTN_Q_BIAS, &[3]).expect("present q bias"),
        vec![1.0, 2.0, 3.0]
    );
    assert_eq!(
        load_fused_kv_bias(&map, &path, CROSS_ATTN_K_BIAS, CROSS_ATTN_V_BIAS, 3)
            .expect("present kv biases"),
        vec![4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
    );
    assert!(load_optional_bias(&map, &path, CROSS_ATTN_Q_BIAS, &[2]).is_err());
    std::fs::remove_file(path).expect("cleanup");
}
