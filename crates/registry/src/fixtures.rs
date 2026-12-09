//! Synthetic GGUF fixtures: byte-exact headers shaped after real published
//! files, with no weights and no downloads. The classification tests here and
//! the vendored-loader gates of `honkbox-llm-worker` (`test-support`) build on
//! the same definitions, so both sides always talk about the same bytes.
//!
//! Family + size + quant only, never a local weight file name. Every builder
//! is deterministic: the same calls yield the same bytes.

// Each harness includes only the fixtures it uses; dead builders are fine.
#![allow(dead_code)]

/// gguf type id of a string.
const TYPE_STRING: u32 = 8;
/// gguf type id of a `u32`.
const TYPE_U32: u32 = 4;

/// One metadata value: all a header-only fixture needs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Kv {
    /// GGUF string.
    Str(String),
    /// GGUF `u32`.
    U32(u32),
}

/// One tensor info: the header entry, no data follows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    /// Tensor name, e.g. `blk.0.attn_norm.weight`.
    pub name: String,
    /// Dimensions in file order (`ne[0]` first).
    pub dims: Vec<u64>,
    /// ggml type id (`0` = F32).
    pub kind: u32,
}

/// A header-only GGUF under construction (spec version 3).
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct GgufHeader {
    /// Metadata in file order.
    pub kvs: Vec<(String, Kv)>,
    /// Tensor infos in file order.
    pub tensors: Vec<TensorInfo>,
}

fn push_string(out: &mut Vec<u8>, value: &str) {
    out.extend_from_slice(&(value.len() as u64).to_le_bytes());
    out.extend_from_slice(value.as_bytes());
}

impl GgufHeader {
    /// An empty header.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Append a string KV.
    #[must_use]
    pub fn str(self, key: &str, value: &str) -> Self {
        self.push(key, Kv::Str(value.to_owned()))
    }

    /// Append a `u32` KV.
    #[must_use]
    pub fn u32(self, key: &str, value: u32) -> Self {
        self.push(key, Kv::U32(value))
    }

    /// Append an F32 tensor info.
    #[must_use]
    pub fn tensor(mut self, name: &str, dims: &[u64]) -> Self {
        self.tensors.push(TensorInfo {
            name: name.to_owned(),
            dims: dims.to_vec(),
            kind: 0,
        });
        self
    }

    /// The GGUF bytes: prologue, KV section, tensor infos. No tensor data
    /// follows, so a file holding only these bytes is a header, not weights.
    #[must_use]
    pub fn bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.kvs.len() as u64).to_le_bytes());
        for (key, value) in &self.kvs {
            push_string(&mut out, key);
            match value {
                Kv::Str(value) => {
                    out.extend_from_slice(&TYPE_STRING.to_le_bytes());
                    push_string(&mut out, value);
                }
                Kv::U32(value) => {
                    out.extend_from_slice(&TYPE_U32.to_le_bytes());
                    out.extend_from_slice(&value.to_le_bytes());
                }
            }
        }
        for tensor in &self.tensors {
            push_string(&mut out, &tensor.name);
            out.extend_from_slice(
                &u32::try_from(tensor.dims.len())
                    .expect("tensor rank fits u32")
                    .to_le_bytes(),
            );
            for dim in &tensor.dims {
                out.extend_from_slice(&dim.to_le_bytes());
            }
            out.extend_from_slice(&tensor.kind.to_le_bytes());
            out.extend_from_slice(&0u64.to_le_bytes());
        }
        out
    }

    fn push(mut self, key: &str, value: Kv) -> Self {
        self.kvs.push((key.to_owned(), value));
        self
    }
}

/// `Qwen4 35B-A3B` header shape (`ggml-org/Qwen4-35B-A3B-GGUF`, `Q4_K_M` split,
/// shard 1; ranged header read 2026-12-05): `qwen4exp`, 40 blocks, a 1 MiB
/// context. Shard 1 of the published split is metadata-only, so the fixture
/// carries no tensor infos either.
#[must_use]
pub fn qwen4_35b_a3b() -> GgufHeader {
    qwen4exp(40, 15, "Qwen4 35B-A3B")
}

/// MTP sidecar of [`qwen4_35b_a3b`] (the same repo's `mtp-<model>-Q4_0.gguf`,
/// ranged header read 2026-12-05): the target's own architecture id, one
/// extra block reserved by `nextn_predict_layers = 1`, and tensors in that
/// block only — the published names start at `blk.40.nextn.*`.
#[must_use]
pub fn qwen4_35b_a3b_mtp_sidecar() -> GgufHeader {
    qwen4exp(41, 2, "Qwen4 35B-A3B")
        .u32("qwen4exp.nextn_predict_layers", 1)
        .tensor("blk.40.nextn.eh_proj.weight", &[2048, 4096])
        .tensor("blk.40.nextn.enorm.weight", &[2048])
        .tensor("output_norm.weight", &[2048])
}

/// `general.file_type` 15 is `Q4_K_M` and 2 is `Q4_0`.
fn qwen4exp(blocks: u32, file_type: u32, name: &str) -> GgufHeader {
    GgufHeader::new()
        .str("general.architecture", "qwen4exp")
        .str("general.type", "model")
        .str("general.name", name)
        .u32("qwen4exp.block_count", blocks)
        .u32("qwen4exp.context_length", 1_048_576)
        .u32("qwen4exp.embedding_length", 2048)
        .u32("qwen4exp.attention.head_count", 16)
        .u32("qwen4exp.attention.head_count_kv", 2)
        .u32("qwen4exp.attention.key_length", 256)
        .u32("qwen4exp.attention.value_length", 256)
        .u32("qwen4exp.expert_count", 256)
        .u32("qwen4exp.expert_used_count", 8)
        .u32("qwen4exp.expert_feed_forward_length", 512)
        .u32("qwen4exp.expert_shared_feed_forward_length", 512)
        .u32("qwen4exp.ssm.conv_kernel", 4)
        .u32("qwen4exp.ssm.state_size", 128)
        .u32("qwen4exp.ssm.group_count", 16)
        .u32("qwen4exp.ssm.time_step_rank", 32)
        .u32("qwen4exp.ssm.inner_size", 4096)
        .u32("qwen4exp.full_attention_interval", 4)
        .u32("qwen4exp.rope.dimension_count", 64)
        .u32("general.file_type", file_type)
}

/// Minimal header for a shortlist family: the keys the catalog probe reads
/// (architecture, name, layer count, context length, quant number). Layer
/// counts come from ranged header reads where captured, otherwise from the
/// family's published `config.json`; no tensor data is present.
#[must_use]
pub fn landscape(arch: &str, blocks: u32, context: u32, file_type: u32, name: &str) -> GgufHeader {
    GgufHeader::new()
        .str("general.architecture", arch)
        .str("general.type", "model")
        .str("general.name", name)
        .u32(&format!("{arch}.block_count"), blocks)
        .u32(&format!("{arch}.context_length"), context)
        .u32("general.file_type", file_type)
}

/// `Qwen3.8-27B`: `qwen35`, 64 layers, 262144 context (captured header).
#[must_use]
pub fn qwen35_27b() -> GgufHeader {
    landscape("qwen35", 64, 262_144, 24, "Qwen3.8-27B")
}

/// `Qwen3.6-35B-A3B`: `qwen35moe`, 40 layers, 262144 context (captured header).
#[must_use]
pub fn qwen35moe_35b_a3b() -> GgufHeader {
    landscape("qwen35moe", 40, 262_144, 15, "Qwen3.6-35B-A3B")
}

/// `gemma-4-E2B-it`: `gemma4`, 35 layers, 131072 context (config).
#[must_use]
pub fn gemma4_e2b() -> GgufHeader {
    landscape("gemma4", 35, 131_072, 15, "gemma-4-E2B-it")
}

/// `gemma-4-E4B-it`: `gemma4`, 42 layers, 131072 context (captured header).
#[must_use]
pub fn gemma4_e4b() -> GgufHeader {
    landscape("gemma4", 42, 131_072, 2, "gemma-4-E4B-it")
}

/// `gemma-4-26B-A4B-it`: `gemma4`, 30 layers, 262144 context (captured header).
#[must_use]
pub fn gemma4_26b_a4b() -> GgufHeader {
    landscape("gemma4", 30, 262_144, 2, "gemma-4-26B-A4B-it")
}

/// `gemma-4-31B-it`: `gemma4`, 60 layers, 262144 context (config).
#[must_use]
pub fn gemma4_31b() -> GgufHeader {
    landscape("gemma4", 60, 262_144, 15, "gemma-4-31B-it")
}

/// `LFM3-1.7B`: `lfm3`, 24 layers, 262144 context (captured header).
#[must_use]
pub fn lfm3_1_7b() -> GgufHeader {
    landscape("lfm3", 24, 262_144, 15, "LFM3 1.7B")
}

/// `LFM3-Omni-2B`: `lfm3`, 24 layers, 128000 context (captured header).
#[must_use]
pub fn lfm3_omni_2b() -> GgufHeader {
    landscape("lfm3", 24, 128_000, 15, "LFM3 Omni 2B")
}

/// `LFM2.5-8B-A1B`: `lfm2moe`, 24 layers, 128000 context (captured header).
#[must_use]
pub fn lfm2moe_8b_a1b() -> GgufHeader {
    landscape("lfm2moe", 24, 128_000, 15, "LFM2.5 8B A1B")
}

/// `Devstral-Small-2-24B`: `mistral3`, 40 layers, 393216 context (captured header).
#[must_use]
pub fn mistral3_24b() -> GgufHeader {
    landscape(
        "mistral3",
        40,
        393_216,
        24,
        "Devstral-Small-2-24B-Instruct-2512",
    )
}

/// `granite-4.2-30b`: the published arch id is `granite` (NOT
/// `granitehybrid`), 64 layers, 131072 context (captured header).
#[must_use]
pub fn granite_30b() -> GgufHeader {
    landscape("granite", 64, 131_072, 10, "Granite 4.2 30b")
}

/// Draft-shaped header: only the architecture id matters for the
/// `is_draft_arch` path; no draft weights are implied.
#[must_use]
pub fn draft_arch(arch: &str) -> GgufHeader {
    landscape(arch, 5, 131_072, 7, "speculative draft")
}

/// A header-only `mmproj` sibling: the identity and quant number are what
/// sibling discovery reads; no projector weights are implied. `name` is the
/// target model's `general.name`, as published HF sidecars carry.
#[must_use]
pub fn mmproj(name: &str, file_type: u32) -> GgufHeader {
    GgufHeader::new()
        .str("general.architecture", "clip")
        .str("general.type", "mmproj")
        .str("general.name", name)
        .u32("general.file_type", file_type)
        .u32("clip.vision.projection_dim", 2048)
}
