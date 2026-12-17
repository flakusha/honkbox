//! Synthetic checkpoint and inputs for the reduced graph.
//!
//! Every tensor the real loader reads, with exact dyadic values, packed as
//! in-memory safetensors. Nothing is downloaded or read from a repository
//! file: the golden records the digest of these bytes, and a CPU test loads
//! them through `UnetRealWeights::load`.

use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::sync::atomic::{AtomicU64, Ordering};

const ROOT: &str = "model.diffusion_model.";
const TIME_EMBED: usize = 1280;
const CONTEXT_DIM: usize = 768;
const CONTEXT_ROWS: usize = 77;
const LATENT_SIDE: usize = 8;

/// One synthetic tensor.
struct Tensor {
    name: String,
    shape: Vec<usize>,
    values: Vec<f32>,
}

/// Exact dyadic pattern: integer multiples of 1/256 in [-8/256, 8/256].
fn synth(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|index| {
            let code = (index.wrapping_mul(37).wrapping_add(seed.wrapping_mul(101))) % 17;
            (f32::from(u16::try_from(code).expect("code fits u16")) - 8.0) / 256.0
        })
        .collect()
}

/// Collects the synthetic tensors in checkpoint order.
#[derive(Default)]
struct Builder {
    tensors: Vec<Tensor>,
    seed: usize,
}

impl Builder {
    fn next_seed(&mut self) -> usize {
        let seed = self.seed;
        self.seed += 1;
        seed
    }

    fn push(&mut self, name: String, values: Vec<f32>, shape: Vec<usize>) {
        self.tensors.push(Tensor {
            name,
            shape,
            values,
        });
    }

    fn tensor(&mut self, name: String, shape: Vec<usize>) {
        let seed = self.next_seed();
        self.push(name, synth(shape.iter().product(), seed), shape);
    }

    fn conv(&mut self, prefix: &str, in_c: usize, out_c: usize, kernel: usize) {
        self.tensor(
            format!("{prefix}.weight"),
            vec![out_c, in_c, kernel, kernel],
        );
        self.tensor(format!("{prefix}.bias"), vec![out_c]);
    }

    /// Group-norm affine pair; the gain stays near 1 so norms stay sane on a device.
    fn norm(&mut self, prefix: &str, channels: usize) {
        let seed = self.next_seed();
        let gain = synth(channels, seed)
            .iter()
            .map(|value| 0.75 + value * 2.0)
            .collect();
        self.push(format!("{prefix}.weight"), gain, vec![channels]);
        self.tensor(format!("{prefix}.bias"), vec![channels]);
    }

    fn linear(&mut self, prefix: &str, out_dim: usize, in_dim: usize) {
        self.tensor(format!("{prefix}.weight"), vec![out_dim, in_dim]);
        self.tensor(format!("{prefix}.bias"), vec![out_dim]);
    }

    fn resnet(&mut self, block: &str, in_c: usize, out_c: usize) {
        let key = |suffix: &str| format!("{ROOT}{block}.{suffix}");
        self.norm(&key("in_layers.0"), in_c);
        self.conv(&key("in_layers.2"), in_c, out_c, 3);
        self.linear(&key("emb_layers.1"), out_c, TIME_EMBED);
        self.norm(&key("out_layers.0"), out_c);
        self.conv(&key("out_layers.3"), out_c, out_c, 3);
        if in_c != out_c {
            self.conv(&key("skip_connection"), in_c, out_c, 1);
        }
    }
}

/// Every tensor the reduced graph loads, in checkpoint order.
fn reduced_tensors() -> Vec<Tensor> {
    let mut builder = Builder::default();
    builder.conv(&format!("{ROOT}input_blocks.0.0"), 4, 320, 3);
    builder.resnet("input_blocks.1.0", 320, 320);
    builder.conv(&format!("{ROOT}input_blocks.3.0.op"), 320, 320, 3);
    builder.resnet("input_blocks.4.0", 320, 640);
    builder.conv(&format!("{ROOT}input_blocks.6.0.op"), 640, 640, 3);
    builder.resnet("input_blocks.7.0", 640, TIME_EMBED);
    builder.conv(
        &format!("{ROOT}input_blocks.9.0.op"),
        TIME_EMBED,
        TIME_EMBED,
        3,
    );
    builder.resnet("middle_block.0", TIME_EMBED, TIME_EMBED);
    let attention = format!("{ROOT}middle_block.1.transformer_blocks.0.attn2.");
    for (projection, in_dim) in [
        ("to_q", TIME_EMBED),
        ("to_k", CONTEXT_DIM),
        ("to_v", CONTEXT_DIM),
    ] {
        builder.tensor(
            format!("{attention}{projection}.weight"),
            vec![TIME_EMBED, in_dim],
        );
        builder.tensor(format!("{attention}{projection}.bias"), vec![TIME_EMBED]);
    }
    builder.linear(&format!("{attention}to_out.0"), TIME_EMBED, TIME_EMBED);
    builder.resnet("middle_block.2", TIME_EMBED, TIME_EMBED);
    builder.conv(
        &format!("{ROOT}output_blocks.7.0.skip_connection"),
        TIME_EMBED,
        640,
        1,
    );
    builder.conv(
        &format!("{ROOT}output_blocks.10.0.skip_connection"),
        640,
        320,
        1,
    );
    builder.norm(&format!("{ROOT}out.0"), 320);
    builder.conv(&format!("{ROOT}out.2"), 320, 4, 3);
    builder.linear(&format!("{ROOT}time_embed.0"), TIME_EMBED, 320);
    builder.linear(&format!("{ROOT}time_embed.2"), TIME_EMBED, TIME_EMBED);
    builder.tensors
}

/// Pack `tensors` as an in-memory F32 safetensors checkpoint.
fn pack(tensors: &[Tensor]) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for tensor in tensors {
        let start = payload.len();
        for value in &tensor.values {
            payload.extend_from_slice(&value.to_le_bytes());
        }
        header.insert(
            tensor.name.clone(),
            serde_json::json!({
                "dtype": "F32",
                "shape": &tensor.shape,
                "data_offsets": [start, payload.len()],
            }),
        );
    }
    let header = serde_json::to_vec(&header).expect("safetensors header");
    let mut bytes = Vec::with_capacity(8 + header.len() + payload.len());
    bytes.extend_from_slice(
        &u64::try_from(header.len())
            .expect("header length fits u64")
            .to_le_bytes(),
    );
    bytes.extend_from_slice(&header);
    bytes.extend_from_slice(&payload);
    bytes
}

/// The reduced graph's synthetic checkpoint, packed once per test process.
pub(super) static REDUCED_CHECKPOINT: LazyLock<Vec<u8>> =
    LazyLock::new(|| pack(&reduced_tensors()));

/// Synthetic latent `[1,4,8,8]`, context `[77,768]` and timestep of the
/// reduced run.
pub(super) fn reduced_inputs() -> (Vec<f32>, Vec<f32>, usize) {
    (
        synth(4 * LATENT_SIDE * LATENT_SIDE, 31),
        synth(CONTEXT_ROWS * CONTEXT_DIM, 67),
        100,
    )
}

/// A checkpoint written to a unique temp file and removed on drop.
pub(super) struct TempCheckpoint(PathBuf);

impl TempCheckpoint {
    /// Write `bytes` to a new temp file.
    pub fn write(bytes: &[u8]) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let path = honkbox_residency::bucket_dir("ash-tests")
            .expect("tmp bucket")
            .join(format!(
                "honkbox-ash-block-goldens-{}-{}.safetensors",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed)
            ));
        std::fs::write(&path, bytes).expect("write stub checkpoint");
        Self(path)
    }

    /// Path of the written file.
    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempCheckpoint {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}
