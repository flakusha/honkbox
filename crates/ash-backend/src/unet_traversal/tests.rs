use super::*;
use crate::VkError;
use crate::unet_checkpoint::UnetInputKeys;
use crate::unet_input::UnetInputShape;
use std::time::{SystemTime, UNIX_EPOCH};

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

fn checkpoint() -> (std::path::PathBuf, CheckpointMap) {
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, count, dims) in [
        ("down.kernel", 4, vec![1usize, 1, 2, 2]),
        ("down.bias", 1, vec![1]),
        ("block0.kernel", 9, vec![1, 1, 3, 3]),
        ("block0.bias", 1, vec![1]),
        ("block0.gamma", 1, vec![1]),
        ("block0.beta", 1, vec![1]),
        ("up.kernel", 4, vec![1, 1, 2, 2]),
        ("up.bias", 1, vec![1]),
    ] {
        let start = payload.len();
        for index in 0..count {
            let value = f32::from(u8::try_from(index % 5).expect("0..5")) * 0.1 - 0.1;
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
            "honkbox-ash-traversal-{}-{stamp}.safetensors",
            std::process::id()
        ));
    std::fs::write(&path, &bytes).expect("write checkpoint");
    (path.clone(), CheckpointMap::read(&path).expect("map"))
}

static BLOCKS: [crate::unet_stack::UnetStackBlockSpec<'static>; 1] =
    [crate::unet_stack::UnetStackBlockSpec {
        keys: UnetInputKeys {
            kernel: "block0.kernel",
            bias: "block0.bias",
            gamma: "block0.gamma",
            beta: "block0.beta",
        },
        shape: UnetInputShape {
            batch: 1,
            in_c: 1,
            out_c: 1,
            in_h: 4,
            in_w: 4,
            kernel: 3,
            stride: 1,
            padding: 1,
            groups: 1,
        },
    }];
static NORM: [f32; 1] = [1.0];
static ZERO: [f32; 1] = [0.0];
static PROJECTION: [f32; 1] = [0.5];
static W1: [f32; 4] = [0.1, 0.2, -0.3, 0.4];
static W2: [f32; 2] = [0.5, -0.6];
static ONE: [f32; 1] = [1.0];

struct Fixture {
    path: std::path::PathBuf,
    map: CheckpointMap,
    down_shape: UnetDownsampleShape,
    up_shape: UnetUpsampleShape,
    vae_up_shape: ConvTransposeShape,
    vae_proj_shape: ConvShape,
    vae_weights_storage: Vec<f32>,
}

impl Fixture {
    fn new() -> Self {
        let (path, map) = checkpoint();
        Self {
            path,
            map,
            down_shape: UnetDownsampleShape {
                batch: 1,
                in_c: 1,
                out_c: 1,
                in_h: 8,
                in_w: 8,
                kernel: 2,
                stride: 2,
                padding: 0,
            },
            up_shape: UnetUpsampleShape {
                batch: 1,
                in_c: 1,
                out_c: 1,
                in_h: 4,
                in_w: 4,
                kernel: 2,
                stride: 2,
                padding: 0,
            },
            vae_up_shape: ConvTransposeShape {
                batch: 1,
                in_c: 1,
                out_c: 1,
                in_h: 8,
                in_w: 8,
                out_h: 16,
                out_w: 16,
                kernel: 2,
                stride: 2,
                padding: 0,
            },
            vae_proj_shape: ConvShape {
                batch: 1,
                in_c: 1,
                out_c: 1,
                in_h: 16,
                in_w: 16,
                out_h: 16,
                out_w: 16,
                kernel: 1,
                stride: 1,
                padding: 0,
            },
            vae_weights_storage: vec![0.5_f32, -0.25, 0.75, 1.0],
        }
    }

    fn config(&self) -> UnetTraversalConfig<'_> {
        UnetTraversalConfig {
            down_keys: UnetDownsampleKeys {
                kernel: "down.kernel",
                bias: "down.bias",
            },
            down_shape: self.down_shape,
            predict: UnetPredictConfig {
                timestep: crate::timestep::TimestepWeights { w1: &W1, w2: &W2 },
                timestep_dim: 2,
                timestep_hidden: 2,
                blocks: &BLOCKS,
                attention: crate::unet_attention::UnetAttentionWeights {
                    gamma: &NORM,
                    beta: &ZERO,
                    wq: &ONE,
                    wk: &ONE,
                    wv: &ONE,
                    wo: &ONE,
                },
                attention_shape: crate::unet_attention::UnetAttentionShape {
                    batch: 1,
                    channels: 1,
                    height: 4,
                    width: 4,
                    groups: 1,
                },
                cross: crate::unet_predict::UnetCrossConfig {
                    weights: crate::cross_attention::CrossAttentionWeights {
                        wq: &ONE,
                        wkv: &[1.0_f32, 1.0],
                        wo: &ONE,
                    },
                    context_rows: 1,
                    heads: 1,
                },
                eps: 1e-5,
            },
            up_keys: UnetUpsampleKeys {
                kernel: "up.kernel",
                bias: "up.bias",
            },
            up_shape: self.up_shape,
            vae_up_shape: self.vae_up_shape,
            vae_proj_shape: self.vae_proj_shape,
            vae_groups: 1,
            vae_weights: VaeWeights {
                up_weights: &self.vae_weights_storage,
                up_bias: &ZERO,
                norm_gamma: &NORM,
                norm_beta: &ZERO,
                proj_weights: &PROJECTION,
                proj_bias: &ZERO,
            },
            eps: 1e-5,
        }
    }
}

#[test]
fn traversal_matches_manual_stage_sequence() {
    let Some(device) = device() else { return };
    let fixture = Fixture::new();
    let config = fixture.config();
    let latent: Vec<f32> = (0..64)
        .map(|i| f32::from(u8::try_from(i).expect("0..64")) * 0.05 - 0.3)
        .collect();
    let conditioning = [0.2_f32];

    let actual = UnetTraversal::new(&device, 1)
        .expect("traversal")
        .run(
            &latent,
            5,
            &conditioning,
            &fixture.map,
            &fixture.path,
            &config,
        )
        .expect("run");

    let down = UnetDownsample::new(Arc::clone(&device))
        .expect("down")
        .run(
            &latent,
            &fixture.map,
            &fixture.path,
            &config.down_keys,
            config.down_shape,
        )
        .expect("down run");
    let predicted = UnetPredictor::new(&device, 1)
        .expect("predictor")
        .predict(
            &down,
            5,
            &conditioning,
            &fixture.map,
            &fixture.path,
            &config.predict,
        )
        .expect("predict");
    let up = UnetUpsample::new(Arc::clone(&device))
        .expect("up")
        .run(
            &predicted,
            &latent,
            &fixture.map,
            &fixture.path,
            &config.up_keys,
            config.up_shape,
        )
        .expect("up run");
    let expected = VaeDecode::new(device)
        .expect("vae")
        .run(
            &up,
            config.vae_up_shape,
            1,
            1e-5,
            config.vae_proj_shape,
            &config.vae_weights,
        )
        .expect("vae run");
    assert_eq!(actual.len(), 256);
    assert_eq!(actual.len(), expected.len());
    for (got, want) in actual.iter().zip(&expected) {
        assert!((got - want).abs() < 1e-6, "got {got}, want {want}");
    }
    std::fs::remove_file(&fixture.path).expect("cleanup");
}

#[test]
fn sample_uses_each_timestep_and_decodes_once() {
    let Some(device) = device() else { return };
    let fixture = Fixture::new();
    let config = fixture.config();
    let latent: Vec<f32> = (0..64)
        .map(|i| f32::from(u8::try_from(i).expect("0..64")) * 0.05 - 0.3)
        .collect();
    let cumprod = [0.3_f32, 0.6, 0.9];
    let context = [0.2_f32];
    let traversal = UnetTraversal::new(&device, 1).expect("traversal");
    let stepped = traversal
        .sample(
            &latent,
            &SampleConfig {
                timesteps: &[5, 4],
                context: &context,
                cumprod: &cumprod,
            },
            &fixture.map,
            &fixture.path,
            &config,
        )
        .expect("stepped sample");
    let constant = traversal
        .sample(
            &latent,
            &SampleConfig {
                timesteps: &[5, 5],
                context: &context,
                cumprod: &cumprod,
            },
            &fixture.map,
            &fixture.path,
            &config,
        )
        .expect("constant sample");
    assert_eq!(stepped.len(), 256);
    assert_ne!(
        stepped, constant,
        "each timestep must change the prediction"
    );
    assert!(matches!(
        traversal.sample(
            &latent,
            &SampleConfig {
                timesteps: &[5],
                context: &context,
                cumprod: &cumprod
            },
            &fixture.map,
            &fixture.path,
            &config
        ),
        Err(UnetStackError::Shape(_))
    ));
    std::fs::remove_file(&fixture.path).expect("cleanup");
}

#[test]
fn traversal_rejects_mismatched_skip_shape() {
    let Some(device) = device() else { return };
    let mut fixture = Fixture::new();
    fixture.up_shape.stride = 1;
    let config = fixture.config();
    let traversal = UnetTraversal::new(&device, 1).expect("traversal");
    assert!(matches!(
        traversal.run(&[0.0; 64], 5, &[0.0], &fixture.map, &fixture.path, &config),
        Err(UnetStackError::Shape(_))
    ));
    std::fs::remove_file(&fixture.path).expect("cleanup");
}
