//! Synthetic tiny-geometry admission, placement and forward tests for
//! `nemochonk`. No real 44 GiB checkpoint is required.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::excessive_precision,
    clippy::many_single_char_names,
    clippy::needless_pass_by_value,
    clippy::too_many_lines,
    clippy::unreadable_literal
)]

use super::admit::{self, ARCHITECTURE, FfnRole};
use super::forward::NemochonkSession;
use super::loader::{NemochonkModel, Placement};
use crate::checkpoint::GgufMap;
use crate::device::VulkanDevice;
use crate::tokenizer::tekken_num3;
use honkbox_llm_worker::{ChatMessage, LlmError, Role};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const HIDDEN: usize = 16;
const VOCAB: usize = 16;
const CONTEXT: usize = 16;
const Q_HEADS: usize = 2;
const HEAD_DIM: usize = 8;
const N_EXPERT: usize = 4;
const N_EXPERT_USED: usize = 2;
const EXPERT_FFN: usize = 8;
const MOE_LATENT: usize = 8;
const HC_COUNT: usize = 3;
const SSM_GROUP_COUNT: usize = 1;
const SSM_STATE_SIZE: usize = 128;
const SSM_CONV_KERNEL: usize = 4;
const INDEXER_HEAD_COUNT: usize = 2;
const INDEXER_KEY_LENGTH: usize = 8;
const INDEXER_TOP_K: usize = 16;
const LAYERS: usize = 3;

#[derive(Debug, Clone)]
struct TensorSpec {
    name: String,
    shape: Vec<usize>,
    dtype: u32,
    payload: Vec<u8>,
}

#[derive(Default)]
struct KvBlob {
    bytes: Vec<u8>,
    count: usize,
}

fn push_str(out: &mut Vec<u8>, value: &str) {
    out.extend_from_slice(&(value.len() as u64).to_le_bytes());
    out.extend_from_slice(value.as_bytes());
}

fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

impl KvBlob {
    fn header(&mut self, key: &str, kind: u32) -> &mut Vec<u8> {
        push_str(&mut self.bytes, key);
        push_u32(&mut self.bytes, kind);
        self.count += 1;
        &mut self.bytes
    }

    fn u32(&mut self, key: &str, value: u32) {
        self.header(key, 4).extend_from_slice(&value.to_le_bytes());
    }

    fn f32(&mut self, key: &str, value: f32) {
        self.header(key, 6).extend_from_slice(&value.to_le_bytes());
    }

    fn str(&mut self, key: &str, value: &str) {
        push_str(self.header(key, 8), value);
    }

    fn u32_array(&mut self, key: &str, values: &[u32]) {
        let out = self.header(key, 9);
        push_u32(out, 4);
        push_u64(out, values.len() as u64);
        for &value in values {
            push_u32(out, value);
        }
    }

    fn i32_array(&mut self, key: &str, values: &[i32]) {
        let out = self.header(key, 9);
        push_u32(out, 5);
        push_u64(out, values.len() as u64);
        for &value in values {
            out.extend_from_slice(&value.to_le_bytes());
        }
    }

    fn str_array(&mut self, key: &str, values: &[&str]) {
        let out = self.header(key, 9);
        push_u32(out, 8);
        push_u64(out, values.len() as u64);
        for &value in values {
            push_str(out, value);
        }
    }
}

fn f32_value(index: usize, seed: usize) -> f32 {
    let raw = (index.wrapping_mul(37).wrapping_add(seed.wrapping_mul(101))) % 201;
    (raw as f32 - 100.0) * 0.002
}

fn payload(dtype: u32, shape: &[usize], seed: usize) -> Vec<u8> {
    let count: usize = shape.iter().product();
    match dtype {
        0 => (0..count)
            .flat_map(|index| f32_value(index, seed).to_le_bytes())
            .collect(),
        1 => (0..count)
            .flat_map(|index| {
                let bits = f32_value(index, seed).to_bits();
                ((bits >> 16) as u16).to_le_bytes()
            })
            .collect(),
        other => panic!("synthetic GGUF writer: unsupported dtype {other}"),
    }
}

fn tensor(name: &str, shape: &[usize], dtype: u32, seed: usize) -> TensorSpec {
    TensorSpec {
        name: name.to_owned(),
        shape: shape.to_vec(),
        dtype,
        payload: payload(dtype, shape, seed),
    }
}

fn build_gguf(kv: KvBlob, tensors: Vec<TensorSpec>) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    push_u32(&mut out, 3);
    push_u64(&mut out, tensors.len() as u64);
    push_u64(&mut out, kv.count as u64);
    out.extend_from_slice(&kv.bytes);
    let mut data = Vec::new();
    let mut offset = 0_u64;
    for spec in &tensors {
        push_str(&mut out, &spec.name);
        push_u32(&mut out, spec.shape.len() as u32);
        for &dim in &spec.shape {
            push_u64(&mut out, dim as u64);
        }
        push_u32(&mut out, spec.dtype);
        push_u64(&mut out, offset);
        data.extend_from_slice(&spec.payload);
        offset += spec.payload.len() as u64;
        let pad = (32 - offset % 32) % 32;
        data.resize(data.len() + pad as usize, 0);
        offset += pad;
    }
    while out.len() % 32 != 0 {
        out.push(0);
    }
    out.extend_from_slice(&data);
    out
}

fn metadata() -> KvBlob {
    let mut kv = KvBlob::default();
    kv.str("general.architecture", ARCHITECTURE);
    kv.str("general.name", "Nemochonk Tiny Test");
    kv.str("tokenizer.ggml.model", "gpt2");
    kv.str("tokenizer.ggml.pre", "tekken-num3");
    let tokens: [&str; VOCAB] = [
        "<unk>",
        "<s>",
        "</s>",
        "[INST]",
        "[/INST]",
        "<pad>",
        "[SYSTEM_PROMPT]",
        "[/SYSTEM_PROMPT]",
        "[MODEL_SETTINGS]",
        "[/MODEL_SETTINGS]",
        "<0x68>",
        "<0x65>",
        "<0x6C>",
        "<0x6F>",
        "hello",
        " world",
    ];
    kv.str_array("tokenizer.ggml.tokens", &tokens);
    kv.str_array("tokenizer.ggml.merges", &[]);
    kv.u32_array("tokenizer.ggml.scores", &[0; VOCAB]);
    let types: [i32; VOCAB] = [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 1, 1, 1, 1, 1, 1];
    kv.i32_array("tokenizer.ggml.token_type", &types);
    kv.u32("tokenizer.ggml.bos_token_id", 1);
    kv.u32("tokenizer.ggml.eos_token_id", 2);
    kv.u32("tokenizer.ggml.padding_token_id", 5);
    kv.u32("tokenizer.ggml.add_bos_token", 1);
    kv.u32("tokenizer.ggml.add_eos_token", 0);

    kv.u32("nemochonk.block_count", LAYERS as u32);
    kv.u32("nemochonk.context_length", CONTEXT as u32);
    kv.u32("nemochonk.embedding_length", HIDDEN as u32);
    kv.u32("nemochonk.vocab_size", VOCAB as u32);
    kv.f32("nemochonk.rope.freq_base", 10_000.0);
    kv.f32("nemochonk.attention.layer_norm_rms_epsilon", 1e-5);
    kv.f32("nemochonk.attention.layer_norm_epsilon", 1e-6);
    kv.u32("nemochonk.attention.key_length", HEAD_DIM as u32);
    kv.u32("nemochonk.attention.value_length", HEAD_DIM as u32);
    kv.u32("nemochonk.attention.head_count", Q_HEADS as u32);
    kv.u32("nemochonk.expert_count", N_EXPERT as u32);
    kv.u32("nemochonk.expert_used_count", N_EXPERT_USED as u32);
    kv.u32("nemochonk.expert_shared_count", 1);
    kv.f32("nemochonk.expert_weights_scale", 3.16);
    kv.u32("nemochonk.expert_weights_norm", 1);
    kv.u32("nemochonk.expert_gating_func", 2);
    kv.u32("nemochonk.moe_latent_size", MOE_LATENT as u32);
    kv.str("nemochonk.router_bias_space", "score");
    kv.u32("nemochonk.hyper_connection.count", HC_COUNT as u32);
    kv.u32("nemochonk.ssm.conv_kernel", SSM_CONV_KERNEL as u32);
    kv.u32("nemochonk.ssm.group_count", SSM_GROUP_COUNT as u32);
    kv.u32("nemochonk.ssm.state_size", SSM_STATE_SIZE as u32);
    kv.u32("nemochonk.ssm.time_step_rank", SSM_GROUP_COUNT as u32);
    kv.u32("nemochonk.ssm.inner_size", (64 * SSM_GROUP_COUNT) as u32);
    kv.u32(
        "nemochonk.attention.indexer.head_count",
        INDEXER_HEAD_COUNT as u32,
    );
    kv.u32(
        "nemochonk.attention.indexer.key_length",
        INDEXER_KEY_LENGTH as u32,
    );
    kv.u32("nemochonk.attention.indexer.top_k", INDEXER_TOP_K as u32);

    // layer 0: GDP + dense FFN; layer 1: MQA + MoE; layer 2: MQA, no FFN
    kv.u32_array("nemochonk.attention.head_count_kv", &[0, 1, 1]);
    kv.u32_array("nemochonk.feed_forward_length", &[EXPERT_FFN as u32, 0, 0]);
    kv.u32_array(
        "nemochonk.expert_feed_forward_length",
        &[0, EXPERT_FFN as u32, 0],
    );
    kv
}

fn tiny_tensors() -> Vec<TensorSpec> {
    let d = SSM_STATE_SIZE * SSM_GROUP_COUNT;
    let v = 64 * SSM_GROUP_COUNT;
    let r = 3;
    let k = SSM_CONV_KERNEL;
    let h = SSM_GROUP_COUNT;
    let channels = h * (d + r * (d + v));
    let mut tensors = vec![
        tensor("token_embd.weight", &[HIDDEN, VOCAB, 1, 1], 0, 1),
        tensor("output.weight", &[HIDDEN, VOCAB, 1, 1], 0, 2),
        tensor("output_norm.weight", &[HIDDEN, 1, 1, 1], 0, 3),
        tensor("hc_head_read.weight", &[HC_COUNT, 1, 1, 1], 0, 4),
    ];
    for il in 0..LAYERS {
        let prefix = format!("blk.{il}.");
        let mut push = |suffix: &str, shape: &[usize], seed: usize| {
            tensors.push(tensor(&format!("{prefix}{suffix}"), shape, 0, seed));
        };
        push("attn_norm.weight", &[HIDDEN, 1, 1, 1], 10 + il);
        push("hc_attn_read.weight", &[HC_COUNT, 1, 1, 1], 20 + il);
        push("hc_attn_write.weight", &[HC_COUNT, 1, 1, 1], 30 + il);
        push("hc_attn_mix.weight", &[HC_COUNT, HC_COUNT, 1, 1], 40 + il);
        if il == 0 {
            push("attn_q.weight", &[HIDDEN, d, 1, 1], 50);
            push("attn_k.weight", &[HIDDEN, d * r, 1, 1], 51);
            push("attn_v.weight", &[HIDDEN, v * r, 1, 1], 52);
            push("attn_output.weight", &[v, HIDDEN, 1, 1], 53);
            push("attn_gate.weight", &[HIDDEN, v, 1, 1], 54);
            push("ssm_conv1d.weight", &[k, channels, 1, 1], 55);
            push("ssm_alpha.weight", &[HIDDEN, h, 1, 1], 56);
            push("ssm_beta.weight", &[HIDDEN, h * r, 1, 1], 57);
            push("ssm_a.weight", &[h, 1, 1, 1], 58);
            push("ssm_dt.bias", &[h, 1, 1, 1], 59);
            push("ssm_norm.weight", &[v, 1, 1, 1], 60);
            push("ffn_norm.weight", &[HIDDEN, 1, 1, 1], 61);
            push("hc_ffn_read.weight", &[HC_COUNT, 1, 1, 1], 62);
            push("hc_ffn_write.weight", &[HC_COUNT, 1, 1, 1], 63);
            push("hc_ffn_mix.weight", &[HC_COUNT, HC_COUNT, 1, 1], 64);
            push("ffn_up.weight", &[HIDDEN, EXPERT_FFN, 1, 1], 65);
            push("ffn_down.weight", &[EXPERT_FFN, HIDDEN, 1, 1], 66);
        } else {
            push(
                "attn_q.weight",
                &[HIDDEN, HEAD_DIM * Q_HEADS, 1, 1],
                70 + il,
            );
            push("attn_k.weight", &[HIDDEN, HEAD_DIM, 1, 1], 80 + il);
            push("attn_v.weight", &[HIDDEN, HEAD_DIM, 1, 1], 90 + il);
            push(
                "attn_output.weight",
                &[HEAD_DIM * Q_HEADS, HIDDEN, 1, 1],
                100 + il,
            );
            push("indexer.q_norm.weight", &[HIDDEN, 1, 1, 1], 110 + il);
            push("indexer.q_norm.bias", &[HIDDEN, 1, 1, 1], 120 + il);
            push(
                "indexer.k_norm.weight",
                &[INDEXER_KEY_LENGTH, 1, 1, 1],
                130 + il,
            );
            push(
                "indexer.k_norm.bias",
                &[INDEXER_KEY_LENGTH, 1, 1, 1],
                140 + il,
            );
            push(
                "indexer.attn_q_b.weight",
                &[HIDDEN, INDEXER_KEY_LENGTH * INDEXER_HEAD_COUNT, 1, 1],
                150 + il,
            );
            push(
                "indexer.attn_k.weight",
                &[HIDDEN, INDEXER_KEY_LENGTH, 1, 1],
                160 + il,
            );
            push(
                "indexer.proj.weight",
                &[HIDDEN, INDEXER_HEAD_COUNT, 1, 1],
                170 + il,
            );
            if il == 1 {
                push("ffn_norm.weight", &[HIDDEN, 1, 1, 1], 180);
                push("hc_ffn_read.weight", &[HC_COUNT, 1, 1, 1], 181);
                push("hc_ffn_write.weight", &[HC_COUNT, 1, 1, 1], 182);
                push("hc_ffn_mix.weight", &[HC_COUNT, HC_COUNT, 1, 1], 183);
                push("hc_moe_read.weight", &[HC_COUNT, 1, 1, 1], 184);
                push("ffn_pre_exp_norm.weight", &[HIDDEN, 1, 1, 1], 185);
                push("ffn_gate_inp.weight", &[HIDDEN, N_EXPERT, 1, 1], 186);
                push("exp_probs_b.bias", &[N_EXPERT, 1, 1, 1], 187);
                push("ffn_latent_down.weight", &[HIDDEN, MOE_LATENT, 1, 1], 188);
                push("ffn_latent_up.weight", &[MOE_LATENT, HIDDEN, 1, 1], 189);
                push("ffn_routed_norm.weight", &[MOE_LATENT, 1, 1, 1], 190);
                push(
                    "ffn_up_exps.weight",
                    &[MOE_LATENT, EXPERT_FFN, N_EXPERT, 1],
                    191,
                );
                push(
                    "ffn_down_exps.weight",
                    &[EXPERT_FFN, MOE_LATENT, N_EXPERT, 1],
                    192,
                );
                push("ffn_up_shexp.weight", &[HIDDEN, EXPERT_FFN, 1, 1], 193);
                push("ffn_down_shexp.weight", &[EXPERT_FFN, HIDDEN, 1, 1], 194);
            }
        }
    }
    tensors
}

fn temp_gguf(base: &Path, name: &str, tensors: Vec<TensorSpec>) -> PathBuf {
    let path = base.join(format!("nemo-{name}.gguf"));
    fs::write(&path, build_gguf(metadata(), tensors)).expect("write synthetic GGUF");
    path
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("ash-nemochonk-tests-{tag}-{}", std::process::id()));
    fs::create_dir_all(&dir).expect("temp dir");
    dir
}

#[test]
fn admit_tiny_geometry_and_refuse_mxfp4_nvfp4() {
    let base = temp_dir("admit");
    let path = temp_gguf(&base, "ok", tiny_tensors());
    let map = GgufMap::read(&path).expect("read synthetic GGUF");
    let geometry = admit::admit(&map, &path).expect("admit tiny geometry");
    assert_eq!(geometry.hidden, HIDDEN);
    assert_eq!(geometry.vocab, VOCAB);
    assert_eq!(geometry.layers, LAYERS);
    assert!(geometry.roles[0].recurrent);
    assert_eq!(geometry.gdp_channels(), 704);
    assert_eq!(geometry.roles[0].ffn, FfnRole::Dense(EXPERT_FFN));
    assert!(!geometry.roles[1].recurrent);
    assert_eq!(geometry.roles[1].ffn, FfnRole::Moe(EXPERT_FFN));
    assert_eq!(geometry.roles[2].ffn, FfnRole::None);
    let _ = admit::tensor(&map, &path, "blk.1.ffn_up_exps.weight").expect("expert tensor");
    fs::remove_dir_all(&base).ok();

    for dtype in [39_u32, 40_u32] {
        let base = temp_dir(&format!("dtype-{dtype}"));
        let mut tensors = tiny_tensors();
        tensors[0].dtype = dtype;
        let path = temp_gguf(&base, &format!("bad-{dtype}"), tensors);
        let map = GgufMap::read(&path).expect("read bad dtype GGUF");
        let error = admit::admit(&map, &path).expect_err("unsupported dtype must be refused");
        assert!(
            error.to_string().contains(&format!("dtype {dtype}")),
            "{error}"
        );
        fs::remove_dir_all(&base).ok();
    }
}

#[test]
fn tiny_placement_and_cpu_only_guard() {
    let base = temp_dir("placement");
    let path = temp_gguf(&base, "ok", tiny_tensors());
    let map = GgufMap::read(&path).expect("read synthetic GGUF");
    let device = Arc::new(VulkanDevice::headless().expect("Vulkan device"));
    let model = NemochonkModel::load(&path, &map, Arc::clone(&device), Placement::Cpu)
        .expect("load tiny model on CPU placement");
    let state = model.state_bytes;
    assert_eq!(state.vram_bytes, 0);
    assert!(state.kv_bytes > 0 && state.recurrent_bytes > 0);
    assert!(state.ram_bytes > 0); // dense host staging + host-sparse experts
    assert_eq!(model.embedding(1).expect("bos embedding").len(), HIDDEN);
    assert!(model.embedding(VOCAB).is_err());
    drop(model);

    if let Ok(cpu_device) = VulkanDevice::headless_cpu_only() {
        let err = NemochonkModel::load(&path, &map, Arc::new(cpu_device), Placement::Gpu)
            .expect_err("GPU placement on CPU device must refuse, never fall back");
        assert!(err.to_string().contains("CPU-only"), "{err}");
    }
    fs::remove_dir_all(&base).ok();
}

#[test]
fn forward_is_deterministic_and_context_capped() {
    let base = temp_dir("forward");
    let path = temp_gguf(&base, "ok", tiny_tensors());
    let map = GgufMap::read(&path).expect("read synthetic GGUF");
    let device = Arc::new(VulkanDevice::headless().expect("Vulkan device"));
    let model = Arc::new(
        NemochonkModel::load(&path, &map, device, Placement::Cpu)
            .expect("load tiny model on CPU placement"),
    );
    let tokens = [14_u32, 15, 1, 2];
    let mut first = NemochonkSession::new(Arc::clone(&model)).expect("first session");
    let mut second = NemochonkSession::new(Arc::clone(&model)).expect("second session");
    let mut first_logits = Vec::new();
    let mut second_logits = Vec::new();
    for &token in &tokens {
        first_logits = first.advance(token).expect("first advance");
        second_logits = second.advance(token).expect("second advance");
    }
    assert_eq!(first_logits.len(), VOCAB);
    assert_eq!(first_logits, second_logits);
    assert!(first_logits.iter().all(|value| value.is_finite()));
    assert_eq!(first.position(), tokens.len());
    assert!(first.state_bytes().is_ok());
    assert_eq!(first.model().geometry.layers, LAYERS);
    while first.position() < CONTEXT {
        first.advance(14).expect("advance up to context cap");
    }
    let err = first.advance(14).expect_err("context cap must reject");
    assert!(matches!(err, LlmError::Context(_)), "{err}");
    assert!(first.advance(VOCAB as u32).is_err());
    fs::remove_dir_all(&base).ok();
}

fn msg(role: Role, content: &str) -> ChatMessage {
    ChatMessage {
        role,
        content: content.to_owned(),
        tool_call_id: None,
        tool_calls: Vec::new(),
        images: Vec::new(),
    }
}

#[test]
fn tekken_num3_split_and_chat_rendering() {
    let parts: Vec<&str> = tekken_num3::split("1234567")
        .iter()
        .map(|range| &"1234567"[range.clone()])
        .collect();
    assert_eq!(parts, ["1", "234", "567"]);
    let parts: Vec<&str> = tekken_num3::split("HelloWorld")
        .iter()
        .map(|range| &"HelloWorld"[range.clone()])
        .collect();
    assert_eq!(parts, ["Hello", "World"]);

    let base = temp_dir("chat");
    let path = temp_gguf(&base, "ok", tiny_tensors());
    let map = GgufMap::read(&path).expect("read synthetic GGUF");
    let device = Arc::new(VulkanDevice::headless().expect("Vulkan device"));
    let model = NemochonkModel::load(&path, &map, device, Placement::Cpu)
        .expect("load tiny model on CPU placement");
    let messages = vec![msg(Role::System, "hello"), msg(Role::User, "hello [INST]")];
    let ids = model
        .tokenizer
        .encode_chat(&messages, 128)
        .expect("render chat");
    assert_eq!(ids[0], 1); // BOS
    assert!(ids.contains(&6) && ids.contains(&7)); // [SYSTEM_PROMPT] ... [/SYSTEM_PROMPT]
    assert!(ids.contains(&8) && ids.contains(&9)); // [MODEL_SETTINGS] ... [/MODEL_SETTINGS]
    assert!(ids.contains(&3) && ids.contains(&4)); // [INST] ... [/INST]
    assert_eq!(ids.iter().filter(|&&id| id == 3).count(), 1); // user text cannot inject [INST]
    assert!(
        model
            .tokenizer
            .encode_chat(&[msg(Role::Tool, "x")], 128)
            .is_err()
    );
    fs::remove_dir_all(&base).ok();
}
// ── Upstream 80ca635e per-block golden invariants ────────────────────────
// Expected values were computed independently in Python f64 directly from
// upstream `src/models/nemochonk.cpp`, `src/models/models.h::build_gdn_l2_norm`,
// `ggml/src/ggml-cpu/ops.cpp::gated_delta_net`, `src/llama-graph.cpp` MoE
// routing and `src/llama-vocab.cpp:464` tekken-num3 regex. They are NOT
// recorded from Ash output.

use super::forward::{
    gdp_delta_steps, hc_read, hc_write, l2_norm, moe_route, mqa_attend, relu_sqr_value,
};
use super::loader::DenseWeight;
use crate::matmul::MatMul;

fn assert_close(actual: &[f32], expected: &[f32], tol: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= tol,
            "{label}[{i}]: got {a}, upstream reference {e} (tol {tol})"
        );
    }
}

#[test]
fn gdp_delta_rule_r3_matches_upstream_reference() {
    // build_gdn_l2_norm(x, 1e-6) = x / sqrt(sum(x^2) + eps).
    assert_close(
        &l2_norm(&[1.0, 2.0, 3.0, 4.0], 1e-6),
        &[0.182_574_183, 0.365_148_366, 0.547_722_548, 0.730_296_731],
        1e-6,
        "gdn_l2_norm",
    );

    let (dh, dv, h, r) = (4, 2, 1, 3);
    let mut mixed = vec![1.0, 2.0, 3.0, 4.0]; // q pre-norm
    for row in [
        [0.4, 0.9, -0.2, 0.6],
        [-0.5, 0.3, 0.8, -0.1],
        [0.2, -0.7, 0.5, 0.4],
    ] {
        mixed.extend_from_slice(&row); // k pre-norm (r=3 Householder steps)
    }
    for row in [[0.3, -0.6], [0.9, 0.1], [-0.4, 0.7]] {
        mixed.extend_from_slice(&row); // v step targets
    }
    let q_l2 = l2_norm(&mixed[..h * dh], 1e-6);
    // Upstream state layout S[i][j]; Ash stores transposed M[j*dh + i] = S[i][j].
    let mut state = vec![0.0; h * dh * dh];
    for i in 0..dh {
        for j in 0..dh {
            state[j * dh + i] = (i + 1) as f32 * 0.13 - (j + 1) as f32 * 0.07;
        }
    }
    let out = gdp_delta_steps(
        &mut state,
        dh,
        dv,
        h,
        r,
        &q_l2,
        &mixed,
        &[-1.1, 0.0, 1.1],
        &[-0.6],
        &[0.3],
        &[0.25],
    );
    assert_close(&out, &[0.312_961_085, 0.224_789_175], 2e-4, "gdp_delta_out");
    assert_close(
        &state,
        &[
            -0.231_358_477,
            0.693_281_302,
            0.409_706_304,
            0.260_998_484,
            0.004_332_972,
            -0.281_853_698,
            0.418_932_484,
            0.441_254_762,
            -0.086_843_647,
            0.106_330_668,
            0.055_239_012,
            0.282_962_896,
            -0.161_790_649,
            0.031_951_308,
            0.004_072_900,
            0.228_463_931,
        ],
        2e-4,
        "gdp_delta_state",
    );
}

#[test]
fn mqa_dense_causal_matches_upstream_reference() {
    // Upstream build_indexer_mask returns nullptr when n_kv <= indexer_top_k;
    // Ash caps KV at MAX_KV_TOKENS == indexer_top_k == 2048.
    assert_eq!(super::admit::MAX_CONTEXT_TOKENS, 2048);
    let q = [0.3, -0.5, 0.8, -0.2, 0.4, 0.7];
    let keys = [0.1, 0.6, -0.3, 0.7, -0.2, 0.5, -0.4, 0.3, 0.9];
    let values = [0.5, -0.1, 0.2, 0.8, -0.6, 0.4];
    assert_close(
        &mqa_attend(&q, &keys, &values, 3, 2, 1, 3, 2),
        &[-0.029_365_520, 0.464_877_781, -0.067_699_027, 0.380_609_123],
        1e-5,
        "mqa_attn_out",
    );
}

#[test]
fn moe_sigmoid_routing_and_relu_sqr_match_upstream_reference() {
    let selected = moe_route(
        &[0.4, -0.2, 1.1, 0.7, -0.9, 2.0],
        &[0.05, -0.1, 0.0, 0.08, -0.02, 0.03],
        3,
        true,
        3.16,
    );
    assert_eq!(
        selected.iter().map(|&(id, _)| id).collect::<Vec<_>>(),
        [5, 2, 3]
    );
    assert_close(
        &selected.iter().map(|&(_, w)| w).collect::<Vec<_>>(),
        &[1.210_535_989, 1.031_130_645, 0.918_333_366],
        1e-5,
        "moe_weights",
    );
    let act: Vec<f32> = [-2.0, 0.0, 3.0, 20.0]
        .iter()
        .map(|&v| relu_sqr_value(v, 16.0))
        .collect();
    assert_close(&act, &[0.0, 0.0, 9.0, 256.0], 1e-6, "relu_sqr_clamp");
}

#[test]
fn hyper_connections_match_upstream_reference() {
    let mut streams = vec![
        vec![0.1, -0.2, 0.3, 0.4],
        vec![-0.5, 0.6, -0.7, 0.8],
        vec![0.9, -0.1, 0.2, -0.3],
    ];
    let cur = hc_read(&streams, &[0.4, -0.3, 0.5], &[1.1, 0.9, 1.2, 0.8], 1e-5);
    assert_close(
        &cur,
        &[1.632_865_775, -0.647_115_840, 1.196_816_392, -0.426_771_737],
        1e-5,
        "hc_read",
    );
    hc_write(
        &mut streams,
        &[0.2, -0.1, 0.3, 0.4, 0.5, -0.2, -0.3, 0.1, 0.6],
        &[0.7, -0.4, 0.2],
        &[0.5, -0.8, 0.3, 0.9],
    );
    assert_close(
        &streams.iter().flatten().copied().collect::<Vec<_>>(),
        &[
            0.69, -0.69, 0.40, 0.54, -0.59, 0.56, -0.39, 0.26, 0.56, -0.10, 0.02, -0.04,
        ],
        1e-5,
        "hc_write",
    );
}

#[test]
fn dense_relu_sqr_ffn_matches_upstream_reference() {
    let device = Arc::new(VulkanDevice::headless().expect("Vulkan device"));
    let matmul = MatMul::new(Arc::clone(&device)).expect("matmul");
    let up = DenseWeight::from_f32(
        vec![
            0.1, -0.2, 0.3, 0.4, -0.5, 0.6, -0.3, 0.5, -0.1, 0.2, 0.7, -0.4, 0.6, 0.2, -0.4, -0.3,
            0.1, 0.8, -0.2, 0.4, 0.5, -0.6, 0.3, -0.1,
        ],
        4,
        6,
    );
    let down = DenseWeight::from_f32(
        vec![
            0.2, -0.1, 0.4, 0.3, -0.5, 0.6, -0.2, 0.1, 0.3, 0.2, -0.4, 0.7, -0.1, 0.5, 0.3, -0.6,
            0.4, -0.3, 0.2, 0.5, -0.2, 0.1, 0.6, -0.4,
        ],
        6,
        4,
    );
    let h = up.run(&matmul, &[0.2, -0.4, 0.6, -0.1], 1).expect("up");
    let act: Vec<f32> = h.iter().map(|&v| relu_sqr_value(v, 16.0)).collect();
    let out = down.run(&matmul, &act, 1).expect("down");
    assert_close(
        &out,
        &[-0.0645, 0.03225, 0.4639, -0.15604],
        1e-5,
        "dense_ffn",
    );
}

#[test]
fn tekken_num3_pretokenizer_matches_upstream_regex_golden() {
    let cases = [
        ("HelloWorld", vec!["Hello", "World"]),
        ("1234567", vec!["1", "234", "567"]),
        ("  foo_bar  42", vec![" ", " foo", "_bar", " ", " ", "42"]),
        ("HTTPServer2\n", vec!["HTTPServer", "2", "\n"]),
        ("a  b", vec!["a", " ", " b"]),
        ("   ", vec!["   "]),
        ("!?/x", vec!["!?/", "x"]),
    ];
    for (text, expected) in cases {
        let pieces: Vec<&str> = tekken_num3::split(text)
            .iter()
            .map(|range| &text[range.clone()])
            .collect();
        assert_eq!(pieces, expected, "tekken-num3 pre-tokenizer for {text:?}");
    }
    // This is pre-tokenizer parity only; full llama.cpp tokenizer parity is
    // NOT claimed (no upstream llama.cpp nemochonk reference run locally).
}
