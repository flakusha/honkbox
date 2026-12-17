use super::*;
use crate::VkError;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn checkpoint(kernel: &[f32], bias: &[f32]) -> (std::path::PathBuf, CheckpointMap) {
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, values, dims) in [
        ("down.kernel", kernel, vec![1usize, 1, 2, 2]),
        ("down.bias", bias, vec![1]),
    ] {
        let start = payload.len();
        for value in values {
            payload.extend_from_slice(&value.to_le_bytes());
        }
        let end = payload.len();
        header.insert(
            name.to_owned(),
            serde_json::json!({
                "dtype": "F32",
                "shape": dims,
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
            "honkbox-ash-downsample-{}-{}-{stamp}.safetensors",
            std::process::id(),
            TEMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
    std::fs::write(&path, &bytes).expect("write checkpoint");
    (path.clone(), CheckpointMap::read(&path).expect("map"))
}

fn device() -> Option<Arc<VulkanDevice>> {
    match VulkanDevice::headless() {
        Ok(device) => Some(Arc::new(device)),
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => {
            eprintln!("skipping: no usable Vulkan environment");
            None
        }
        Err(e) => panic!("vulkan api failed: {e:?}"),
    }
}

#[test]
fn downsample_halves_spatial_size_and_matches_cpu() {
    let Some(device) = device() else { return };
    let (path, map) = checkpoint(&[0.5, -0.25, 0.75, 1.0], &[0.1]);
    let shape = UnetDownsampleShape {
        batch: 1,
        in_c: 1,
        out_c: 1,
        in_h: 4,
        in_w: 4,
        kernel: 2,
        stride: 2,
        padding: 0,
    };
    let input: Vec<f32> = (0..16)
        .map(|i| f32::from(u8::try_from(i).expect("0..16")) * 0.25)
        .collect();
    let actual = UnetDownsample::new(device)
        .expect("pipeline")
        .run(
            &input,
            &map,
            &path,
            &UnetDownsampleKeys {
                kernel: "down.kernel",
                bias: "down.bias",
            },
            shape,
        )
        .expect("run");
    let weights = [0.5_f32, -0.25, 0.75, 1.0];
    let expected: Vec<f32> = [0usize, 2, 8, 10]
        .iter()
        .map(|&origin| {
            let row = origin / 4;
            let col = origin % 4;
            input[row * 4 + col] * weights[0]
                + input[row * 4 + col + 1] * weights[1]
                + input[(row + 1) * 4 + col] * weights[2]
                + input[(row + 1) * 4 + col + 1] * weights[3]
                + 0.1
        })
        .collect();
    assert_eq!(shape.output().expect("output"), (2, 2));
    assert_eq!(actual.len(), expected.len());
    for (got, want) in actual.iter().zip(&expected) {
        assert!((got - want).abs() < 1e-6, "got {got}, want {want}");
    }
    std::fs::remove_file(path).expect("cleanup");
}

#[test]
fn downsample_checks_keys_and_geometry() {
    let Some(device) = device() else { return };
    let (path, map) = checkpoint(&[1.0; 4], &[0.0]);
    let pipeline = UnetDownsample::new(device).expect("pipeline");
    let keys = UnetDownsampleKeys {
        kernel: "down.kernel",
        bias: "missing.bias",
    };
    let shape = UnetDownsampleShape {
        batch: 1,
        in_c: 1,
        out_c: 1,
        in_h: 4,
        in_w: 4,
        kernel: 2,
        stride: 2,
        padding: 0,
    };
    assert!(pipeline.run(&[0.0; 16], &map, &path, &keys, shape).is_err());
    assert!(UnetDownsampleShape { stride: 0, ..shape }.output().is_err());
    std::fs::remove_file(path).expect("cleanup");
}
