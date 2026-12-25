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
/// gguf type id of an `f32`.
const TYPE_F32: u32 = 6;
/// gguf type id of an array.
const TYPE_ARRAY: u32 = 9;

/// One metadata value: all a fixture needs.
#[derive(Debug, Clone, PartialEq)]
pub enum Kv {
    /// GGUF string.
    Str(String),
    /// GGUF `u32`.
    U32(u32),
    /// GGUF `f32`.
    F32(f32),
    /// GGUF array of `u32`.
    U32Array(Vec<u32>),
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

/// A GGUF under construction (spec version 3).
#[derive(Debug, Default, Clone, PartialEq)]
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

    /// Append an `f32` KV.
    #[must_use]
    pub fn f32(self, key: &str, value: f32) -> Self {
        self.push(key, Kv::F32(value))
    }

    /// Append an array-of-`u32` KV.
    #[must_use]
    pub fn u32s(self, key: &str, values: &[u32]) -> Self {
        self.push(key, Kv::U32Array(values.to_vec()))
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
        self.bytes_with_offsets(None)
    }

    /// F32 payload bytes of one tensor info.
    fn tensor_bytes(tensor: &TensorInfo) -> usize {
        usize::try_from(tensor.dims.iter().product::<u64>()).expect("tensor fits usize") * 4
    }

    /// Data-section offsets, each tensor padded to the 32-byte alignment.
    fn tensor_offsets(&self) -> Vec<u64> {
        let mut offsets = Vec::with_capacity(self.tensors.len());
        let mut offset = 0u64;
        for tensor in &self.tensors {
            offsets.push(offset);
            let size = u64::try_from(Self::tensor_bytes(tensor)).expect("payload fits u64");
            offset += size.div_ceil(32) * 32;
        }
        offsets
    }

    fn bytes_with_offsets(&self, offsets: Option<&[u64]>) -> Vec<u8> {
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
                Kv::F32(value) => {
                    out.extend_from_slice(&TYPE_F32.to_le_bytes());
                    out.extend_from_slice(&value.to_le_bytes());
                }
                Kv::U32Array(values) => {
                    out.extend_from_slice(&TYPE_ARRAY.to_le_bytes());
                    out.extend_from_slice(&TYPE_U32.to_le_bytes());
                    out.extend_from_slice(&(values.len() as u64).to_le_bytes());
                    for value in values {
                        out.extend_from_slice(&value.to_le_bytes());
                    }
                }
            }
        }
        for (index, tensor) in self.tensors.iter().enumerate() {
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
            let offset = offsets.map_or(0, |offsets| offsets[index]);
            out.extend_from_slice(&offset.to_le_bytes());
        }
        out
    }

    /// The GGUF bytes with every tensor zero-filled: header with per-tensor
    /// data offsets, then each F32 payload padded to 32 bytes like gguf
    /// writers do (`general.alignment` default 32).
    #[must_use]
    pub fn bytes_zero_filled(&self) -> Vec<u8> {
        let offsets = self.tensor_offsets();
        let mut out = self.bytes_with_offsets(Some(&offsets));
        for tensor in &self.tensors {
            while !out.len().is_multiple_of(32) {
                out.push(0);
            }
            out.resize(out.len() + Self::tensor_bytes(tensor), 0);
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

/// Fully-tensored minimal `qwen4exp` trunk for the post-bump loader-success
/// gate: the 40-layer geometry is the one the loader switches on (`case 40`),
/// every dimension is tiny, every tensor is zero-filled F32, and the vocab is
/// the `no_vocab` stub sized by `<arch>.vocab_size`. Layer roles follow
/// `full_attention_interval = 4` (every fourth layer is full attention with
/// the QSA indexer, the rest are Gated `DeltaNet` layers); the FFN is the dense
/// branch (`expert_count` absent), which the arch allows.
#[must_use]
pub fn qwen4exp_minimal_tensored() -> GgufHeader {
    const BLOCKS: u32 = 40;
    fn d(value: u64) -> u32 {
        u32::try_from(value).expect("fixture dim fits u32")
    }
    const N_EMBD: u64 = 8;
    const N_VOCAB: u32 = 8;
    const HC: u64 = 2;
    const HC_DIM: u64 = 16;
    const HC_LR: u64 = 2;
    const HEAD_K: u64 = 4;
    const HEAD_V: u64 = 4;
    const SSM_STATE: u64 = 2;
    const SSM_DT: u64 = 1;
    const KEY_DIM: u64 = SSM_STATE;
    const VALUE_DIM: u64 = SSM_STATE * SSM_DT;
    const IDX_DIM: u64 = 2;

    let mut header = GgufHeader::new()
        .str("general.architecture", "qwen4exp")
        .str("general.type", "model")
        .str("general.name", "Qwen4 minimal")
        .u32("general.file_type", 0)
        .u32("qwen4exp.block_count", BLOCKS)
        .u32("qwen4exp.context_length", 64)
        .u32("qwen4exp.embedding_length", d(N_EMBD))
        .u32("qwen4exp.feed_forward_length", 4)
        .u32("qwen4exp.attention.head_count", 1)
        .u32("qwen4exp.attention.head_count_kv", 1)
        .u32("qwen4exp.attention.key_length", d(HEAD_K))
        .u32("qwen4exp.attention.value_length", d(HEAD_V))
        .f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6)
        .u32("qwen4exp.rope.dimension_count", 4)
        .u32s("qwen4exp.rope.dimension_sections", &[1, 1, 1, 1])
        .u32("qwen4exp.ssm.conv_kernel", 2)
        .u32("qwen4exp.ssm.inner_size", 2)
        .u32("qwen4exp.ssm.state_size", d(SSM_STATE))
        .u32("qwen4exp.ssm.time_step_rank", d(SSM_DT))
        .u32("qwen4exp.ssm.group_count", 1)
        .u32("qwen4exp.full_attention_interval", 4)
        .u32("qwen4exp.hyper_connection.count", d(HC))
        .u32("qwen4exp.hyper_connection.low_rank", d(HC_LR))
        .u32("qwen4exp.attention.indexer.head_count", 1)
        .u32("qwen4exp.attention.indexer.key_length", d(IDX_DIM))
        .u32("qwen4exp.attention.indexer.top_k", d(IDX_DIM))
        .str("tokenizer.ggml.model", "no_vocab")
        .u32("qwen4exp.vocab_size", N_VOCAB)
        .tensor("token_embd.weight", &[N_EMBD, u64::from(N_VOCAB)])
        .tensor("output_hc_norm.weight", &[N_EMBD, HC])
        .tensor("output_hc_down.weight", &[HC_DIM, HC_LR])
        .tensor("output_hc_up.weight", &[HC_LR, HC_DIM]);
    for il in 0..BLOCKS {
        let p = |name: &str| format!("blk.{il}.{name}");
        header = header
            .tensor(&p("hc_attn_norm.weight"), &[N_EMBD, HC])
            .tensor(&p("hc_attn_up.weight"), &[HC_LR, HC_DIM])
            .tensor(&p("hc_attn_down.weight"), &[HC_DIM, HC_LR])
            .tensor(&p("hc_attn_inject.weight"), &[HC_DIM, HC])
            .tensor(&p("hc_ffn_norm.weight"), &[N_EMBD, HC])
            .tensor(&p("hc_ffn_up.weight"), &[HC_LR, HC_DIM])
            .tensor(&p("hc_ffn_down.weight"), &[HC_DIM, HC_LR])
            .tensor(&p("hc_ffn_inject.weight"), &[HC_DIM, HC]);
        if (il + 1) % 4 == 0 {
            header = header
                .tensor(&p("attn_q.weight"), &[N_EMBD, HEAD_K * 2])
                .tensor(&p("attn_k.weight"), &[N_EMBD, HEAD_K])
                .tensor(&p("attn_v.weight"), &[N_EMBD, HEAD_V])
                .tensor(&p("attn_output.weight"), &[HEAD_K, N_EMBD])
                .tensor(&p("attn_q_norm.weight"), &[HEAD_K])
                .tensor(&p("attn_k_norm.weight"), &[HEAD_K])
                .tensor(&p("indexer.q_proj.weight"), &[N_EMBD, IDX_DIM])
                .tensor(&p("indexer.k_proj.weight"), &[N_EMBD, IDX_DIM])
                .tensor(&p("indexer.q_norm.weight"), &[IDX_DIM])
                .tensor(&p("indexer.k_norm.weight"), &[IDX_DIM]);
        } else {
            header = header
                .tensor(&p("attn_qkv.weight"), &[N_EMBD, KEY_DIM * 2 + VALUE_DIM])
                .tensor(&p("attn_gate.weight"), &[N_EMBD, VALUE_DIM])
                .tensor(&p("ssm_conv1d.weight"), &[2, KEY_DIM * 2 + VALUE_DIM])
                .tensor(&p("ssm_dt.bias"), &[SSM_DT])
                .tensor(&p("ssm_a"), &[SSM_DT])
                .tensor(&p("ssm_beta.weight"), &[N_EMBD, SSM_DT])
                .tensor(&p("ssm_alpha.weight"), &[N_EMBD, SSM_DT])
                .tensor(&p("ssm_norm.weight"), &[SSM_STATE])
                .tensor(&p("ssm_out.weight"), &[VALUE_DIM, N_EMBD]);
        }
        header = header
            .tensor(&p("ffn_gate.weight"), &[N_EMBD, 4])
            .tensor(&p("ffn_up.weight"), &[N_EMBD, 4])
            .tensor(&p("ffn_down.weight"), &[4, N_EMBD]);
    }
    header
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

/// `Muse-Glimmer-1.5-30B` header captured from the local GGUF
/// `models--AtomicChat--Muse-Glimmer-1.5-30B-Uncensored-GGUF/blobs/858bb9a4...70365d`
/// (sha256 `858bb9a45458b1e81eb45352596f79bca67a1d6d27cd64717c951260ee70365d`,
/// 15218454048 B, 731 tensors; `.tmp/gguf_header.py --full`,
/// `.tmp/intercom/INTAKE-step0-headers-2026-12-25.md:18,37-39`).
/// The real header spells the architecture `muse-glimmer`; `metadata.rs:372`
/// also accepts the canonical `muse_glimmer` id. Header-only, no weights.
#[must_use]
pub fn muse_glimmer() -> GgufHeader {
    landscape("muse-glimmer", 52, 1_048_576, 30, "Muse-Glimmer-1.5-30B")
        .str("general.size_label", "28B")
        .str("general.license", "apache-2.0")
        .u32("general.quantization_version", 2)
        .u32("muse-glimmer.embedding_length", 6656)
        .u32("muse-glimmer.feed_forward_length", 19968)
        .u32("muse-glimmer.attention.head_count", 32)
        .u32("muse-glimmer.attention.head_count_kv", 2)
        .f32("muse-glimmer.rope.freq_base", 500_000.0)
        .f32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5)
        .u32("muse-glimmer.attention.key_length", 128)
        .u32("muse-glimmer.attention.value_length", 128)
        .f32("muse-glimmer.final_logit_softcapping", 20.0)
        .f32("muse-glimmer.logit_scale", 0.196_116_14)
        .u32("muse-glimmer.attention.sliding_window", 2048)
        // SWA-4 pattern repeated over all 52 layers (13 x [1, 1, 1, 0]).
        .u32s(
            "muse-glimmer.attention.sliding_window_pattern",
            &[1, 1, 1, 0].repeat(13),
        )
        .str("tokenizer.ggml.model", "gpt2")
        .str("tokenizer.ggml.pre", "llama4")
        .u32("tokenizer.ggml.bos_token_id", 200_000)
        .u32("tokenizer.ggml.eos_token_id", 200_001)
        .u32("tokenizer.ggml.padding_token_id", 200_018)
        .u32("tokenizer.ggml.eot_token_id", 200_008)
        .u32("tokenizer.ggml.add_bos_token", 1)
        .u32("tokenizer.ggml.add_sep_token", 0)
}

/// `Inkling-2-Mini` header captured from the local GGUF
/// `models--unsloth--Inkling-2-Mini-GGUF/snapshots/8078d149286eec7193795413b9e0643da6d11fa1/Inkling-2-Mini-UD-Q4_K_XL.gguf`
/// (sha256 `e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3`,
/// 17629760736 B, 744 tensors; `.tmp/gguf_header.py --full`,
/// `.tmp/intercom/INTAKE-step0-headers-2026-12-25.md:44-47`,
/// `.tmp/intercom/SPEC-step1-i-l1-nano-2026-12-25.md`). All 36
/// `inkling2_loop.*` keys + `gpt2` / `inkling2` tokenizer tags are represented;
/// `general.file_type` is 7 (`Q8_0`) in the real header despite the
/// `UD-Q4_K_XL` file name. Per-layer head counts and the sliding-window
/// pattern are `u32` arrays (uncaptured by the scalar-only geometry probe).
/// Header-only, no weights or 201k-entry tokenizer table.
#[must_use]
pub fn inkling2() -> GgufHeader {
    landscape("inkling2_loop", 24, 1_048_576, 7, "Inkling-2-Mini")
        .str("general.size_label", "128x1.8B")
        .u32("general.quantization_version", 2)
        .u32("inkling2_loop.embedding_length", 2304)
        .u32("inkling2_loop.feed_forward_length", 1152)
        .u32s("inkling2_loop.attention.head_count", &[24; 24])
        .u32s("inkling2_loop.attention.head_count_kv", &[8; 24])
        .f32("inkling2_loop.attention.layer_norm_rms_epsilon", 1e-6)
        .u32("inkling2_loop.expert_count", 128)
        .u32("inkling2_loop.expert_used_count", 8)
        .u32("inkling2_loop.attention.key_length", 128)
        .u32("inkling2_loop.attention.value_length", 128)
        .u32("inkling2_loop.loop.count", 3)
        .u32("inkling2_loop.loop.start", 6)
        .u32("inkling2_loop.loop.end", 18)
        .u32("inkling2_loop.loop.gate_rank", 64)
        .u32("inkling2_loop.vocab_size", 201_024)
        .u32("inkling2_loop.vocab_size_unpadded", 200_058)
        .u32("inkling2_loop.expert_feed_forward_length", 1152)
        .u32("inkling2_loop.attention.key_length_swa", 128)
        .u32("inkling2_loop.attention.value_length_swa", 128)
        .u32("inkling2_loop.rope.dimension_count", 0)
        .u32("inkling2_loop.attention.sliding_window", 1024)
        // SWA-5 pattern over 24 layers (4 x [1, 1, 1, 1, 1, 0]).
        .u32s(
            "inkling2_loop.attention.sliding_window_pattern",
            &[1, 1, 1, 1, 1, 0].repeat(4),
        )
        .u32("inkling2_loop.shortconv.l_cache", 4)
        .f32("inkling2_loop.expert_weights_scale", 8.0)
        .f32("inkling2_loop.activation.situ_beta", 4.0)
        .f32("inkling2_loop.activation.situ_linear_beta", 25.0)
        .u32("inkling2_loop.attn_res.block_size", 6)
        .f32("inkling2_loop.final_logit_softcapping", 30.0)
        .u32("inkling2_loop.attention.relative_length", 16)
        .u32("inkling2_loop.attention.relative_extent", 1024)
        .f32("inkling2_loop.attention.qk_clip", 22.627_417)
        .f32("inkling2_loop.attention.relative_clip", 8.0)
        .u32("inkling2_loop.attention.log_scale_floor", 8192)
        .f32("inkling2_loop.attention.log_scale_alpha", 0.1)
        .str("tokenizer.ggml.model", "gpt2")
        .str("tokenizer.ggml.pre", "inkling2")
        .u32("tokenizer.ggml.eos_token_id", 200_006)
        .u32("tokenizer.ggml.eot_token_id", 200_006)
        .u32("tokenizer.ggml.padding_token_id", 199_999)
        .u32("tokenizer.ggml.add_bos_token", 0)
        .u32("tokenizer.ggml.add_eos_token", 0)
        .u32("tokenizer.ggml.clean_spaces", 0)
        .u32("inkling2_loop.loop.varying", 0)
}
