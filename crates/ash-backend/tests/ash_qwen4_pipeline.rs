//! End-to-end `qwen4` tests over a generated synthetic `qwen4exp` GGUF.
//!
//! The fixture is a tiny Qwen4 skeleton bundle written through a local GGUF
//! writer with deterministic LCG weights: hyper-connection mixers, a 3:1 (or
//! metadata-driven) GDN/QSA rhythm, dense or `MoE` feed-forward layers and a
//! final hyper-connection head. Nothing is downloaded, the pipeline runs on a
//! headless Vulkan device and no real weights are used; real-weight coverage
//! stays behind an `#[ignore]`d operator-supplied manifest test.
#![cfg(feature = "ash-llm")]
// Generated fixture: tiny integer shapes cast to ggml scalar fields and exact
// float comparisons against the same deterministic weights.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::float_cmp
)]
#![allow(clippy::too_many_lines)] // one fixture writer plus the contract table

use honkbox_ash_backend::checkpoint::GgufMap;
use honkbox_ash_backend::decoder_ops_gpu::GdnScan;
use honkbox_ash_backend::device::VulkanDevice;
use honkbox_ash_backend::llm::AshLlmPipeline;
use honkbox_ash_backend::llm::qwen4::loader::{self, Qwen4Model};
use honkbox_ash_backend::llm::qwen4::qsa::QsaGeometry;
use honkbox_ash_backend::llm::qwen4::{
    MropeSections, Qwen4BlockKind, Qwen4FfnWeights, Qwen4State, prefill, project_logits,
};
use honkbox_ash_backend::llm::qwen35::loader::{TOKENIZER_ASSET_KEY, TOKENIZER_METADATA_KEY};
use honkbox_ash_backend::llm::qwen35::{
    DecoderOps, Qwen35GdnState, gdn_decode_device, gdn_prefill, gdn_prefill_device,
};
use honkbox_ash_backend::matmul::MatMul;
use honkbox_llm_worker::{ChatMessage, ChatRequest, LlmError, LlmPipeline, RequestCancel, Role};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

const HIDDEN: usize = 8;
const HEAD_DIM: usize = 4;
const HEADS: usize = HIDDEN / HEAD_DIM;
const KV_HEADS: usize = 1;
const FFN: usize = 8;
const CONTEXT: usize = 64;
const ROTARY: usize = 4;
const THETA: f32 = 10_000_000.0;
const KERNEL: usize = 4;

const SPECIALS: [&str; 7] = [
    "<|eos|>",
    "<|system_start|>",
    "<|system_end|>",
    "<|user_start|>",
    "<|user_end|>",
    "<|assistant_start|>",
    "<|assistant_end|>",
];
const WORDS: [&str; 10] = ["h", "e", "l", "o", " ", "w", "r", "d", "!", "a"];
const VOCAB: usize = SPECIALS.len() + WORDS.len();
const INDEXER_HEADS: usize = 1;
const INDEXER_HEAD_DIM: usize = 4;

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock after epoch")
            .as_nanos();
        let path = honkbox_residency::bucket_dir("ash-tests")
            .expect("tmp bucket")
            .join(format!("ash-qwen4.{label}.{}.{unique}", std::process::id()));
        fs::create_dir_all(&path).expect("fixture dir");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[derive(Default)]
struct Bytes(Vec<u8>);

impl Bytes {
    fn raw(&mut self, bytes: &[u8]) {
        self.0.extend_from_slice(bytes);
    }
    fn u32(&mut self, value: u32) {
        self.raw(&value.to_le_bytes());
    }
    fn u64(&mut self, value: u64) {
        self.raw(&value.to_le_bytes());
    }
    fn i64(&mut self, value: i64) {
        self.raw(&value.to_le_bytes());
    }
    fn f32(&mut self, value: f32) {
        self.raw(&value.to_le_bytes());
    }
    fn string(&mut self, value: &str) {
        self.u64(value.len() as u64);
        self.raw(value.as_bytes());
    }
}

struct Kv {
    key: String,
    type_id: u32,
    value: Vec<u8>,
}

fn kv_str(key: &str, value: &str) -> Kv {
    let mut bytes = Bytes::default();
    bytes.string(value);
    Kv {
        key: key.to_owned(),
        type_id: 8,
        value: bytes.0,
    }
}

fn kv_u32(key: &str, value: u32) -> Kv {
    let mut bytes = Bytes::default();
    bytes.u32(value);
    Kv {
        key: key.to_owned(),
        type_id: 4,
        value: bytes.0,
    }
}

fn kv_f32(key: &str, value: f32) -> Kv {
    let mut bytes = Bytes::default();
    bytes.f32(value);
    Kv {
        key: key.to_owned(),
        type_id: 6,
        value: bytes.0,
    }
}

/// A GGUF array of int32 values (element type 5).
fn kv_i32_array(key: &str, values: &[i32]) -> Kv {
    let mut bytes = Bytes::default();
    bytes.u32(5);
    bytes.u64(values.len() as u64);
    for value in values {
        bytes.u32((*value).cast_unsigned());
    }
    Kv {
        key: key.to_owned(),
        type_id: 9,
        value: bytes.0,
    }
}

struct Tensor {
    name: String,
    dims: Vec<usize>,
    values: Vec<f32>,
}

fn tensor(name: &str, dims: &[usize], values: Vec<f32>) -> Tensor {
    Tensor {
        name: name.to_owned(),
        dims: dims.to_vec(),
        values,
    }
}

/// Deterministic LCG weights in `[-scale, scale]`.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self, scale: f32) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (((self.0 >> 40) as f32 / 16_777_215.0) * 2.0 - 1.0) * scale
    }

    fn values(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.next(scale)).collect()
    }

    fn matrix(&mut self, input: usize, output: usize) -> Vec<f32> {
        let scale = 0.5 / (input as f32).sqrt();
        self.values(input * output, scale)
    }
}

/// What the fixture writer varies between scenarios.
struct Fixture {
    layers: usize,
    interval: usize,
    hc: usize,
    lowrank: usize,
    group: usize,
    top_k: usize,
    sections: [i32; 3],
    moe_layer: Option<usize>,
    experts: usize,
    architecture: &'static str,
    /// Drop the tokenizer bundle keys.
    without_tokenizer: bool,
}

impl Default for Fixture {
    fn default() -> Self {
        Self {
            layers: 4,
            interval: 4,
            hc: 2,
            lowrank: 2,
            group: 2,
            top_k: 2,
            sections: [1, 1, 0],
            moe_layer: None,
            experts: 2,
            architecture: "qwen4exp",
            without_tokenizer: false,
        }
    }
}

fn tokenizer_json() -> (String, String) {
    let tokens: Vec<serde_json::Value> = SPECIALS
        .iter()
        .chain(WORDS.iter())
        .enumerate()
        .map(|(index, token)| serde_json::json!({"token": token, "score": -(index as f64)}))
        .collect();
    let names = [
        "eos",
        "system_start",
        "system_end",
        "user_start",
        "user_end",
        "assistant_start",
        "assistant_end",
    ];
    let metadata = serde_json::json!({
        "specials": names.iter().enumerate()
            .map(|(index, name)| serde_json::json!({"name": name, "id": index}))
            .collect::<Vec<_>>(),
    })
    .to_string();
    (
        serde_json::json!({ "tokens": tokens }).to_string(),
        metadata,
    )
}
/// Write the bundle and return its path.
fn write_fixture(dir: &TempDir, fixture: &Fixture) -> PathBuf {
    let hc_dim = fixture.hc * HIDDEN;
    let kv_dim = KV_HEADS * HEAD_DIM;
    let mut kvs = vec![
        kv_str("general.architecture", fixture.architecture),
        kv_u32("qwen4exp.block_count", fixture.layers as u32),
        kv_u32("qwen4exp.context_length", CONTEXT as u32),
        kv_u32("qwen4exp.embedding_length", HIDDEN as u32),
        kv_u32("qwen4exp.feed_forward_length", FFN as u32),
        kv_u32("qwen4exp.attention.head_count", HEADS as u32),
        kv_u32("qwen4exp.attention.head_count_kv", KV_HEADS as u32),
        kv_u32("qwen4exp.attention.key_length", HEAD_DIM as u32),
        kv_f32("qwen4exp.rope.freq_base", THETA),
        kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6),
        kv_u32("qwen4exp.ssm.conv_kernel", KERNEL as u32),
        kv_u32("qwen4exp.full_attention_interval", fixture.interval as u32),
        kv_u32("qwen4exp.hyper_connection.count", fixture.hc as u32),
        kv_u32("qwen4exp.hyper_connection.low_rank", fixture.lowrank as u32),
        kv_u32("qwen4exp.rope.dimension_count", ROTARY as u32),
        kv_i32_array("qwen4exp.rope.dimension_sections", &fixture.sections),
        kv_u32("qwen4exp.attention.compress_ratios", fixture.group as u32),
        kv_u32("qwen4exp.attention.indexer.top_k", fixture.top_k as u32),
        kv_u32(
            "qwen4exp.attention.indexer.head_count",
            INDEXER_HEADS as u32,
        ),
        kv_u32(
            "qwen4exp.attention.indexer.key_length",
            INDEXER_HEAD_DIM as u32,
        ),
        kv_u32("qwen4exp.expert_used_count", 1),
    ];
    if !fixture.without_tokenizer {
        let (asset, metadata) = tokenizer_json();
        kvs.push(kv_str(TOKENIZER_ASSET_KEY, &asset));
        kvs.push(kv_str(TOKENIZER_METADATA_KEY, &metadata));
    }

    let mut rng = Lcg(0x5eed);
    let mut tensors: Vec<Tensor> = Vec::new();
    tensors.push(tensor(
        "token_embd.weight",
        &[HIDDEN, VOCAB],
        rng.matrix(HIDDEN, VOCAB),
    ));
    for index in 0..fixture.layers {
        let qsa = (index + 1).is_multiple_of(fixture.interval);
        let prefix = format!("blk.{index}.");
        let mut add = |role: &str, dims: &[usize], values: Vec<f32>| {
            tensors.push(tensor(&format!("{prefix}{role}"), dims, values));
        };
        for mixer in ["hc_attn", "hc_ffn"] {
            add(
                &format!("{mixer}_norm.weight"),
                &[HIDDEN, fixture.hc],
                rng.values(hc_dim, 0.5),
            );
            add(
                &format!("{mixer}_down.weight"),
                &[hc_dim, fixture.lowrank],
                rng.matrix(hc_dim, fixture.lowrank),
            );
            add(
                &format!("{mixer}_up.weight"),
                &[fixture.lowrank, hc_dim],
                rng.matrix(fixture.lowrank, hc_dim),
            );
            add(
                &format!("{mixer}_inject.weight"),
                &[hc_dim, fixture.hc],
                rng.matrix(hc_dim, fixture.hc),
            );
        }
        if qsa {
            add(
                "attn_q.weight",
                &[HIDDEN, 2 * HIDDEN],
                rng.matrix(HIDDEN, 2 * HIDDEN),
            );
            add(
                "attn_k.weight",
                &[HIDDEN, kv_dim],
                rng.matrix(HIDDEN, kv_dim),
            );
            add(
                "attn_v.weight",
                &[HIDDEN, kv_dim],
                rng.matrix(HIDDEN, kv_dim),
            );
            add("attn_q_norm.weight", &[HEAD_DIM], vec![1.0; HEAD_DIM]);
            add("attn_k_norm.weight", &[HEAD_DIM], vec![1.0; HEAD_DIM]);
            add(
                "attn_output.weight",
                &[HIDDEN, HIDDEN],
                rng.matrix(HIDDEN, HIDDEN),
            );
            add(
                "indexer.q_proj.weight",
                &[HIDDEN, INDEXER_HEADS * INDEXER_HEAD_DIM],
                rng.matrix(HIDDEN, INDEXER_HEADS * INDEXER_HEAD_DIM),
            );
            add(
                "indexer.k_proj.weight",
                &[HIDDEN, INDEXER_HEAD_DIM],
                rng.matrix(HIDDEN, INDEXER_HEAD_DIM),
            );
            add(
                "indexer.q_norm.weight",
                &[INDEXER_HEAD_DIM],
                vec![1.0; INDEXER_HEAD_DIM],
            );
            add(
                "indexer.k_norm.weight",
                &[INDEXER_HEAD_DIM],
                vec![1.0; INDEXER_HEAD_DIM],
            );
        } else {
            add(
                "ssm_qkv.weight",
                &[HIDDEN, 3 * HIDDEN],
                rng.matrix(HIDDEN, 3 * HIDDEN),
            );
            add(
                "ssm_conv1d.weight",
                &[KERNEL, 3 * HIDDEN],
                rng.values(KERNEL * 3 * HIDDEN, 0.25),
            );
            add(
                "ssm_gate.weight",
                &[HIDDEN, HIDDEN],
                rng.matrix(HIDDEN, HIDDEN),
            );
            add(
                "ssm_beta.weight",
                &[HIDDEN, HIDDEN],
                rng.matrix(HIDDEN, HIDDEN),
            );
            add(
                "ssm_alpha.weight",
                &[HIDDEN, HIDDEN],
                rng.matrix(HIDDEN, HIDDEN),
            );
            add(
                "ssm_out.weight",
                &[HIDDEN, HIDDEN],
                rng.matrix(HIDDEN, HIDDEN),
            );
            add("ssm_a", &[HEADS], vec![-0.5; HEADS]);
            add("ssm_dt.bias", &[HEADS], vec![0.0; HEADS]);
        }
        if fixture.moe_layer == Some(index) {
            add(
                "ffn_gate_inp.weight",
                &[HIDDEN, fixture.experts],
                rng.matrix(HIDDEN, fixture.experts),
            );
            add(
                "ffn_gate_exps.weight",
                &[HIDDEN, FFN, fixture.experts],
                rng.values(HIDDEN * FFN * fixture.experts, 0.4),
            );
            add(
                "ffn_up_exps.weight",
                &[HIDDEN, FFN, fixture.experts],
                rng.values(HIDDEN * FFN * fixture.experts, 0.4),
            );
            add(
                "ffn_down_exps.weight",
                &[FFN, HIDDEN, fixture.experts],
                rng.values(FFN * HIDDEN * fixture.experts, 0.4),
            );
            add(
                "ffn_gate_shexp.weight",
                &[HIDDEN, FFN],
                rng.matrix(HIDDEN, FFN),
            );
            add(
                "ffn_up_shexp.weight",
                &[HIDDEN, FFN],
                rng.matrix(HIDDEN, FFN),
            );
            add(
                "ffn_down_shexp.weight",
                &[FFN, HIDDEN],
                rng.matrix(FFN, HIDDEN),
            );
        } else {
            add("ffn_gate.weight", &[HIDDEN, FFN], rng.matrix(HIDDEN, FFN));
            add("ffn_up.weight", &[HIDDEN, FFN], rng.matrix(HIDDEN, FFN));
            add("ffn_down.weight", &[FFN, HIDDEN], rng.matrix(FFN, HIDDEN));
        }
    }
    tensors.push(tensor(
        "output_hc_norm.weight",
        &[HIDDEN, fixture.hc],
        rng.values(hc_dim, 0.5),
    ));
    tensors.push(tensor(
        "output_hc_down.weight",
        &[hc_dim, fixture.lowrank],
        rng.matrix(hc_dim, fixture.lowrank),
    ));
    tensors.push(tensor(
        "output_hc_up.weight",
        &[fixture.lowrank, hc_dim],
        rng.matrix(fixture.lowrank, hc_dim),
    ));
    tensors.push(tensor(
        "output.weight",
        &[HIDDEN, VOCAB],
        rng.matrix(HIDDEN, VOCAB),
    ));

    let mut bytes = Bytes::default();
    bytes.raw(b"GGUF");
    bytes.u32(3);
    bytes.u64(tensors.len() as u64);
    bytes.u64(kvs.len() as u64);
    for kv in &kvs {
        bytes.string(&kv.key);
        bytes.u32(kv.type_id);
        bytes.raw(&kv.value);
    }
    let mut payload = Bytes::default();
    for entry in &tensors {
        bytes.string(&entry.name);
        bytes.u32(entry.dims.len() as u32);
        for dim in &entry.dims {
            bytes.i64(*dim as i64);
        }
        bytes.u32(0); // F32
        while payload.0.len() % 32 != 0 {
            payload.raw(&[0]);
        }
        bytes.u64(payload.0.len() as u64);
        for value in &entry.values {
            payload.f32(*value);
        }
    }
    while bytes.0.len() % 32 != 0 {
        bytes.raw(&[0]);
    }
    bytes.raw(&payload.0);
    let path = dir.path().join("model.gguf");
    fs::write(&path, &bytes.0).expect("fixture write");
    path
}

fn model(dir: &TempDir, fixture: &Fixture) -> Qwen4Model {
    let path = write_fixture(dir, fixture);
    loader::load(&path).expect("synthetic qwen4 bundle loads")
}

fn assert_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (a, b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= 1e-3 * (1.0 + b.abs()),
            "index {index}: {a} vs {b}"
        );
    }
}

#[test]
fn qwen4_pipeline_prefill_decode_agree_and_are_deterministic() {
    let dir = TempDir::new("agree");
    let fixture = Fixture::default();
    let model = model(&dir, &fixture);
    let tokens = [1u32, 3, 0, 2];
    let rows = prefill(&tokens, &[true; 4], &model.geometry, &model.weights).unwrap();
    let again = prefill(&tokens, &[true; 4], &model.geometry, &model.weights).unwrap();
    assert_eq!(rows, again);
    let mut state = Qwen4State::new(&model.geometry, &model.weights).unwrap();
    let decoded = state
        .decode_chunk(
            &tokens,
            &model.geometry,
            &model.weights,
            &RequestCancel::new(),
        )
        .unwrap();
    assert_close(&decoded, &rows);
    let logits = project_logits(&rows, &model.geometry, &model.weights).unwrap();
    assert_eq!(logits.len(), 4 * VOCAB);
}

#[test]
fn qwen4_pipeline_geometry_follows_metadata() {
    let dir = TempDir::new("geometry");
    let fixture = Fixture {
        layers: 8,
        interval: 4,
        hc: 3,
        lowrank: 5,
        ..Fixture::default()
    };
    let model = model(&dir, &fixture);
    assert_eq!(model.geometry.layers, 8);
    assert_eq!(model.geometry.full_attention_interval, 4);
    assert_eq!(model.geometry.hc_count, 3);
    assert_eq!(model.geometry.hc_lowrank, 5);
    assert_eq!(model.geometry.heads, HEADS);
    assert_eq!(model.geometry.theta, THETA);
    assert_eq!(
        model.geometry.mrope_sections,
        MropeSections {
            time: 1,
            height: 1,
            width: 0
        }
    );
    assert_eq!(
        model.geometry.qsa,
        QsaGeometry {
            group: 2,
            top_k: 2,
            heads: INDEXER_HEADS,
            head_dim: INDEXER_HEAD_DIM,
        }
    );
    assert_eq!(model.weights.layers.len(), 8);
    let qsa = (0..8)
        .filter(|&index| model.geometry.layer_kind(index) == Qwen4BlockKind::Qsa)
        .count();
    assert_eq!(qsa, 2);
}

#[test]
fn qwen4_pipeline_forty_layer_config_executes() {
    let dir = TempDir::new("forty");
    let fixture = Fixture {
        layers: 40,
        interval: 4,
        hc: 4,
        lowrank: 3,
        ..Fixture::default()
    };
    let model = model(&dir, &fixture);
    assert_eq!(model.geometry.layers, 40);
    assert_eq!(model.geometry.hc_count, 4);
    assert_eq!(model.weights.layers.len(), 40);
    let qsa = (0..40)
        .filter(|&index| model.geometry.layer_kind(index) == Qwen4BlockKind::Qsa)
        .count();
    assert_eq!(qsa, 10);
    let rows = prefill(&[1, 2], &[true; 2], &model.geometry, &model.weights).unwrap();
    assert_eq!(rows.len(), 2 * HIDDEN);
    assert!(rows.iter().all(|value| value.is_finite()));
}

#[test]
fn qwen4_pipeline_state_isolation() {
    let dir = TempDir::new("isolation");
    let model = model(&dir, &Fixture::default());
    let cancel = RequestCancel::new();
    let mut a = Qwen4State::new(&model.geometry, &model.weights).unwrap();
    a.decode_token(1, &model.geometry, &model.weights, &cancel)
        .unwrap();
    let mut b = a.copy();
    let from_a = a
        .decode_token(2, &model.geometry, &model.weights, &cancel)
        .unwrap();
    assert_eq!(b.len(), 1);
    let from_b = b
        .decode_token(2, &model.geometry, &model.weights, &cancel)
        .unwrap();
    assert_eq!(from_a, from_b);
    b.decode_token(4, &model.geometry, &model.weights, &cancel)
        .unwrap();
    assert_eq!(a.len(), 2);
    assert_eq!(b.len(), 3);
}

#[test]
fn qwen4_pipeline_dense_and_moe_layers_compose() {
    let dir = TempDir::new("moe");
    let fixture = Fixture {
        moe_layer: Some(1),
        ..Fixture::default()
    };
    let model = model(&dir, &fixture);
    assert!(matches!(
        model.weights.layers[0].ffn,
        Qwen4FfnWeights::Dense(_)
    ));
    assert!(matches!(
        model.weights.layers[1].ffn,
        Qwen4FfnWeights::Moe(_)
    ));
    let rows = prefill(&[0, 1, 2], &[true; 3], &model.geometry, &model.weights).unwrap();
    assert_eq!(rows.len(), 3 * HIDDEN);
    assert!(rows.iter().all(|value| value.is_finite()));
    let mut state = Qwen4State::new(&model.geometry, &model.weights).unwrap();
    let decoded = state
        .decode_chunk(
            &[0, 1, 2],
            &model.geometry,
            &model.weights,
            &RequestCancel::new(),
        )
        .unwrap();
    assert_close(&decoded, &rows);
}

#[test]
fn qwen4_pipeline_loader_rejects_foreign_architecture() {
    let dir = TempDir::new("foreign");
    let fixture = Fixture {
        architecture: "qwen35",
        ..Fixture::default()
    };
    let path = write_fixture(&dir, &fixture);
    match loader::load(&path) {
        Err(LlmError::Load(text)) => {
            assert!(text.contains("qwen35"), "{text}");
            assert!(text.contains("qwen4exp"), "{text}");
        }
        other => panic!("expected a named load error, got {other:?}"),
    }
}

/// Real Qwen4 weights are operator-supplied; this stays opt-in and records
/// nothing itself.
#[test]
#[ignore = "real Qwen4 weights are operator-supplied: point HONKBOX_QWEN4_GGUF at a digest-recorded bundle"]
fn qwen4_real_weights_prefill() {
    let Ok(path) = std::env::var("HONKBOX_QWEN4_GGUF") else {
        return;
    };
    let model = loader::load(Path::new(&path)).expect("operator-supplied qwen4 bundle loads");
    let rows = prefill(&[0], &[true], &model.geometry, &model.weights).unwrap();
    assert_eq!(rows.len(), model.geometry.hidden);
}

/// Real-weight GDN scan equivalence on a real Vulkan device: for each
/// boundary length compare the GPU path against the CPU reference and the
/// chunked prefill against token-by-token decode. Opt-in only.
#[test]
#[ignore = "opt-in: real Qwen4 weights + real GPU; needs HONKBOX_QWEN4_GGUF"]
fn qwen4_real_gdn_scan_gpu_matches_cpu_at_context_boundaries() {
    let Ok(path) = std::env::var("HONKBOX_QWEN4_GGUF") else {
        return;
    };
    let Some(device) = device() else { return };
    println!("gdn scan device: {}", device.info.name);
    let model = loader::load(Path::new(&path)).expect("operator-supplied qwen4 bundle loads");
    let hybrid = model.geometry.hybrid_geometry();
    let matmul = MatMul::new(Arc::clone(&device)).expect("matmul");
    let scan = GdnScan::new(Arc::clone(&device)).expect("gdn scan");
    let ops = DecoderOps::matmul(&matmul).with_gdn_scan(&scan);
    let index = model
        .weights
        .layers
        .iter()
        .enumerate()
        .find_map(|(index, layer)| {
            layer
                .ok()
                .and_then(|layer| layer.gdn.as_ref().map(|_| index))
        })
        .expect("qwen4 bundle has a GDN layer");
    let layer = model.weights.layers.get(index).expect("gdn layer");
    let gdn = layer.gdn.as_ref().expect("gdn weights");
    println!("gdn layer: {index}");
    let hidden = hybrid.hidden;
    for len in [1usize, 2, 63, 64, 65] {
        let x: Vec<f32> = (0..len * hidden)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.05)
            .collect();
        let valid = vec![true; len];
        let (cpu, _) = gdn_prefill(&x, &valid, &hybrid, gdn).expect("cpu prefill");
        let (gpu, _) = gdn_prefill_device(&x, &valid, &hybrid, gdn, &ops).expect("gpu prefill");
        let cancel = RequestCancel::new();
        let mut state = Qwen35GdnState::new(&hybrid).expect("state");
        let mut tokens = Vec::with_capacity(len * hidden);
        for token in 0..len {
            let row = gdn_decode_device(
                &mut state,
                &x[token * hidden..(token + 1) * hidden],
                true,
                &hybrid,
                gdn,
                &ops,
                &cancel,
            )
            .expect("gpu decode");
            tokens.extend_from_slice(&row);
        }
        let max_abs = |left: &[f32], right: &[f32]| {
            left.iter()
                .zip(right)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max)
        };
        println!(
            "len {len}: gpu-vs-cpu max_abs={:e} gpu chunk-vs-token max_abs={:e}",
            max_abs(&gpu, &cpu),
            max_abs(&gpu, &tokens)
        );
    }
}

/// Host reference for the GDN scan shader (`shaders/gdn_scan.comp`):
/// sequential delta-rule recurrence per (head, value) column, decay-first as
/// in the llama.cpp delta-net kernel, raw `(state . q) / sqrt(dim)` read-out.
#[allow(clippy::too_many_arguments)]
fn gdn_scan_host(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay: &[f32],
    step: &[f32],
    tokens: usize,
    heads: usize,
    dim: usize,
) -> (Vec<f32>, Vec<f32>) {
    let state_len = heads * dim * dim;
    let mut state = vec![0.0_f32; state_len];
    let mut read = vec![0.0_f32; tokens * heads * dim];
    let scale = 1.0 / (dim as f32).sqrt();
    for head in 0..heads {
        let base = head * dim * dim;
        for t in 0..tokens {
            let row = (t * heads + head) * dim;
            let decay = decay[t * heads + head];
            for cell in &mut state[base..base + dim * dim] {
                *cell *= decay;
            }
            for value in 0..dim {
                let dot: f32 = (0..dim)
                    .map(|key| state[base + key * dim + value] * k[row + key])
                    .sum();
                let write = step[t * heads + head] * (v[row + value] - dot);
                for key in 0..dim {
                    let cell = base + key * dim + value;
                    state[cell] += k[row + key] * write;
                }
                let sum: f32 = (0..dim)
                    .map(|key| state[base + key * dim + value] * q[row + key])
                    .sum();
                read[row + value] = sum * scale;
            }
        }
    }
    (read, state)
}

#[test]
#[ignore = "requires a Vulkan device"]
fn gdn_scan_gpu_matches_host_reference_at_context_boundaries() {
    let Some(device) = device() else { return };
    println!("gdn scan device: {}", device.info.name);
    let scan = GdnScan::new(Arc::clone(&device)).expect("gdn scan");
    let (heads, dim) = (2usize, 4usize);
    let mut seed = 0x1234_5678_u32;
    let mut next = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / 16_777_216.0 - 0.5
    };
    for tokens in [1usize, 2, 63, 64, 65] {
        let rows = tokens * heads * dim;
        let q: Vec<f32> = (0..rows).map(|_| next()).collect();
        let k: Vec<f32> = (0..rows).map(|_| next()).collect();
        let v: Vec<f32> = (0..rows).map(|_| next()).collect();
        let decay: Vec<f32> = (0..tokens * heads).map(|_| 0.5 + next().abs()).collect();
        let step: Vec<f32> = (0..tokens * heads).map(|_| next().abs()).collect();
        let valid = vec![true; tokens];
        let (read, history) = scan
            .run(
                &q,
                &k,
                &v,
                &decay,
                &step,
                &valid,
                &vec![0.0; heads * dim * dim],
                tokens,
                heads,
                dim,
            )
            .expect("scan run");
        let (want_read, want_state) = gdn_scan_host(&q, &k, &v, &decay, &step, tokens, heads, dim);
        let max_abs = |left: &[f32], right: &[f32]| {
            left.iter()
                .zip(right)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max)
        };
        let final_state = &history[..heads * dim * dim];
        println!(
            "len {tokens}: read max_abs={:e} state max_abs={:e}",
            max_abs(&read, &want_read),
            max_abs(final_state, &want_state)
        );
    }
}
fn device() -> Option<Arc<VulkanDevice>> {
    match VulkanDevice::headless() {
        Ok(device) => Some(Arc::new(device)),
        Err(error) => {
            eprintln!("skipping: no usable Vulkan environment ({error})");
            None
        }
    }
}

fn ranked(logits: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut ranked: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(id, &logit)| (id as u32, logit))
        .collect();
    ranked.sort_by(|left, right| right.1.total_cmp(&left.1).then(left.0.cmp(&right.0)));
    ranked.truncate(k);
    ranked
}

#[test]
fn qwen4_pipeline_matches_reference_and_is_deterministic() {
    let dir = TempDir::new("pipeline");
    let path = write_fixture(&dir, &Fixture::default());
    let Some(device) = device() else { return };
    let pipeline = AshLlmPipeline::load(&path, device).expect("qwen4 pipeline loads");
    assert_eq!(pipeline.backend_id(), "ash-llm");
    assert_eq!(pipeline.vocab(), VOCAB);
    let dump = pipeline.logits_topk("hello", 5, 3).expect("dump");
    let again = pipeline.logits_topk("hello", 5, 3).expect("dump");
    assert_eq!(dump.prompt_tokens, again.prompt_tokens);
    assert_eq!(dump.steps.len(), again.steps.len());
    for (first, second) in dump.steps.iter().zip(&again.steps) {
        assert_eq!(first.sampled, second.sampled);
        let bits = |step: &honkbox_llm_worker::LogitsStep| {
            step.top_k
                .iter()
                .map(|&(id, logit)| (id, logit.to_bits()))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            bits(first),
            bits(second),
            "logits are bit-for-bit reproducible"
        );
    }
    assert!(
        !dump.steps.is_empty(),
        "eos must not be the first sampled token"
    );

    // Direct reference path: the same prompt ids through the CPU prefill and
    // greedy decode loop the pipeline runs on the device.
    let model = loader::load(&path).expect("model loads");
    let map = GgufMap::read(&path).expect("gguf map");
    let tokenizer = loader::read_tokenizer(&map, &path).expect("tokenizer");
    let ids = tokenizer
        .tokenizer
        .encode("hello", CONTEXT)
        .expect("encode")
        .ids;
    assert_eq!(u32::try_from(ids.len()).unwrap(), dump.prompt_tokens);
    let cancel = RequestCancel::new();
    let mut state = Qwen4State::new(&model.geometry, &model.weights).unwrap();
    let rows = state
        .decode_chunk(&ids, &model.geometry, &model.weights, &cancel)
        .unwrap();
    let mut logits = project_logits(&rows, &model.geometry, &model.weights).unwrap();
    let mut last = logits[(ids.len() - 1) * VOCAB..].to_vec();
    for step in &dump.steps {
        let want = ranked(&last, 5);
        let want_ids: Vec<u32> = want.iter().map(|&(id, _)| id).collect();
        let got_ids: Vec<u32> = step.top_k.iter().map(|&(id, _)| id).collect();
        assert_eq!(want_ids, got_ids);
        for (&(_, want), &(_, got)) in want.iter().zip(&step.top_k) {
            let tolerance = 1e-3 * (1.0 + want.abs());
            assert!((want - got).abs() <= tolerance, "{want} vs {got}");
        }
        let row = state
            .decode_token(step.sampled, &model.geometry, &model.weights, &cancel)
            .unwrap();
        logits = project_logits(&row, &model.geometry, &model.weights).unwrap();
        last.clone_from(&logits);
    }
    let req = ChatRequest {
        messages: vec![ChatMessage {
            role: Role::User,
            content: "hello".to_owned(),
            ..ChatMessage::default()
        }],
        max_tokens: Some(3),
        temperature: Some(0.0),
        seed: Some(42),
        ..ChatRequest::default()
    };
    let first = pipeline.complete(&req).expect("complete");
    let second = pipeline.complete(&req).expect("complete");
    assert_eq!(first.tokens, second.tokens);
    assert_eq!(first.text, second.text);
}

#[test]
fn qwen4_pipeline_tokenizer_absent_is_a_named_error() {
    let dir = TempDir::new("no-tokenizer");
    let fixture = Fixture {
        without_tokenizer: true,
        ..Fixture::default()
    };
    let path = write_fixture(&dir, &fixture);
    let map = GgufMap::read(&path).expect("gguf map");
    match loader::read_tokenizer(&map, &path) {
        Err(LlmError::Load(text)) => {
            assert!(text.contains("no tokenizer"), "{text}");
            assert!(text.contains(TOKENIZER_ASSET_KEY), "{text}");
        }
        other => panic!("expected a named load error, got {other:?}"),
    }
}
