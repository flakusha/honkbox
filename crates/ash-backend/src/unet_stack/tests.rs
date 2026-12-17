use super::*;
use std::time::{SystemTime, UNIX_EPOCH};

fn shape(in_c: usize, out_c: usize) -> UnetInputShape {
    UnetInputShape {
        batch: 1,
        in_c,
        out_c,
        in_h: 3,
        in_w: 3,
        kernel: 3,
        stride: 1,
        padding: 1,
        groups: 1,
    }
}

fn keys(prefix: &str) -> (String, String, String, String) {
    (
        format!("{prefix}.kernel"),
        format!("{prefix}.bias"),
        format!("{prefix}.gamma"),
        format!("{prefix}.beta"),
    )
}

fn checkpoint_with_two_blocks() -> (std::path::PathBuf, CheckpointMap) {
    let first = keys("block0");
    let second = keys("block1");
    let entries = [
        (first.0.as_str(), vec![3usize, 2, 3, 3], 54),
        (first.1.as_str(), vec![3], 3),
        (first.2.as_str(), vec![3], 3),
        (first.3.as_str(), vec![3], 3),
        (second.0.as_str(), vec![2, 3, 3, 3], 54),
        (second.1.as_str(), vec![2], 2),
        (second.2.as_str(), vec![2], 2),
        (second.3.as_str(), vec![2], 2),
    ];
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, shape, count) in entries {
        let start = payload.len();
        for index in 0..count {
            let value = f32::from(u8::try_from(index % 7).expect("0..7")) * 0.2 - 0.3;
            payload.extend_from_slice(&value.to_le_bytes());
        }
        let end = payload.len();
        header.insert(
            name.to_owned(),
            serde_json::json!({
                "dtype": "F32",
                "shape": shape,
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
            "honkbox-ash-stack-{}-{stamp}.safetensors",
            std::process::id()
        ));
    std::fs::write(&path, &bytes).expect("write checkpoint");
    let map = CheckpointMap::read(&path).expect("map");
    (path, map)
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
fn stack_matches_direct_sequential_blocks() {
    let Some(device) = device() else { return };
    let (path, map) = checkpoint_with_two_blocks();
    let first = keys("block0");
    let second = keys("block1");
    let specs = [
        UnetStackBlockSpec {
            keys: UnetInputKeys {
                kernel: &first.0,
                bias: &first.1,
                gamma: &first.2,
                beta: &first.3,
            },
            shape: shape(2, 3),
        },
        UnetStackBlockSpec {
            keys: UnetInputKeys {
                kernel: &second.0,
                bias: &second.1,
                gamma: &second.2,
                beta: &second.3,
            },
            shape: shape(3, 2),
        },
    ];
    let input: Vec<f32> = (0..18)
        .map(|i| f32::from(u8::try_from(i).expect("0..18")) * 0.05 - 0.4)
        .collect();

    let stack = UnetStack::new(&device, 2).expect("stack");
    let actual = stack.run(&input, &map, &path, &specs, 1e-5).expect("run");

    let mut expected = input;
    for spec in &specs {
        let tensors = load_unet_input(&map, &path, &spec.keys, spec.shape).expect("load");
        let weights = UnetInputWeights {
            kernel: &tensors.kernel,
            bias: &tensors.bias,
            gamma: &tensors.gamma,
            beta: &tensors.beta,
        };
        expected = UnetInputBlock::new(device.clone())
            .expect("block")
            .run(&expected, &weights, spec.shape, 1e-5)
            .expect("direct run");
    }
    assert_eq!(actual.len(), expected.len());
    for (got, want) in actual.iter().zip(&expected) {
        assert!((got - want).abs() < 1e-6, "got {got}, want {want}");
    }
    std::fs::remove_file(path).expect("cleanup");
}

#[test]
fn stack_rejects_bad_chains_and_counts() {
    let Some(device) = device() else { return };
    let (path, map) = checkpoint_with_two_blocks();
    let first = keys("block0");
    let second = keys("block1");
    let good = [
        UnetStackBlockSpec {
            keys: UnetInputKeys {
                kernel: &first.0,
                bias: &first.1,
                gamma: &first.2,
                beta: &first.3,
            },
            shape: shape(2, 3),
        },
        UnetStackBlockSpec {
            keys: UnetInputKeys {
                kernel: &second.0,
                bias: &second.1,
                gamma: &second.2,
                beta: &second.3,
            },
            shape: shape(3, 2),
        },
    ];
    let stack = UnetStack::new(&device, 2).expect("stack");
    assert!(matches!(
        stack.run(&[0.0; 18], &map, &path, &good[..1], 1e-5),
        Err(UnetStackError::Shape(_))
    ));
    let broken = [
        good[0],
        UnetStackBlockSpec {
            shape: shape(2, 2),
            ..good[1]
        },
    ];
    assert!(matches!(
        stack.run(&[0.0; 18], &map, &path, &broken, 1e-5),
        Err(UnetStackError::Shape(_))
    ));
    std::fs::remove_file(path).expect("cleanup");
}
