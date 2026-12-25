//! Synthetic tiny-geometry and real-header admission tests for `inkling2_loop`.

// Synthetic GGUF fixtures use tiny constant geometry; numeric casts are exact by construction.
#![allow(
    clippy::assert_is_empty,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::manual_range_patterns,
    clippy::needless_pass_by_value,
    clippy::too_many_lines
)]

use super::admit::{self, ARCHITECTURE, Geometry, MINI_NAME, MINI_SHA256};
use super::forward::Inkling2Session;
use super::loader::{Inkling2Model, Placement};
use crate::checkpoint::GgufMap;
use crate::device::VulkanDevice;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const HIDDEN: usize = 64;
const Q_HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 32;
const FFN: usize = 64;
const EXPERTS: usize = 4;
const EXPERTS_USED: usize = 2;
const GATE_RANK: usize = 8;
const VOCAB: usize = 16;
const VOCAB_UNPADDED: usize = 12;
const CONTEXT: usize = 64;
const SLIDING_WINDOW: usize = 16;
const LAYERS: usize = 24;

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

    /// Replace one existing KV entry in place (GGUF maps reject duplicate keys).
    fn replace(&mut self, key: &str, kind: u32, value: &[u8]) {
        let mut out = Vec::new();
        let mut pos = 0;
        while pos < self.bytes.len() {
            let klen = u64::from_le_bytes(self.bytes[pos..pos + 8].try_into().unwrap()) as usize;
            let start = pos;
            let vstart = pos + 8 + klen;
            let existing_kind =
                u32::from_le_bytes(self.bytes[vstart..vstart + 4].try_into().unwrap());
            let vlen = match existing_kind {
                4 | 5 | 6 => 4,
                7 => 1,
                8 => {
                    let n =
                        u64::from_le_bytes(self.bytes[vstart + 4..vstart + 12].try_into().unwrap())
                            as usize;
                    8 + n
                }
                9 => {
                    let elem =
                        u32::from_le_bytes(self.bytes[vstart + 4..vstart + 8].try_into().unwrap());
                    let n =
                        u64::from_le_bytes(self.bytes[vstart + 8..vstart + 16].try_into().unwrap())
                            as usize;
                    if elem == 8 {
                        let mut cursor = vstart + 16;
                        for _ in 0..n {
                            let len = u64::from_le_bytes(
                                self.bytes[cursor..cursor + 8].try_into().unwrap(),
                            ) as usize;
                            cursor += 8 + len;
                        }
                        cursor - (vstart + 4)
                    } else {
                        12 + n * match elem {
                            4 | 5 | 6 => 4,
                            other => panic!("unexpected array elem type {other}"),
                        }
                    }
                }
                other => panic!("unexpected KV type {other}"),
            };
            let end = vstart + 4 + vlen;
            if std::str::from_utf8(&self.bytes[start + 8..vstart]).unwrap() == key {
                push_str(&mut out, key);
                push_u32(&mut out, kind);
                out.extend_from_slice(value);
            } else {
                out.extend_from_slice(&self.bytes[start..end]);
            }
            pos = end;
        }
        self.bytes = out;
    }

    fn replace_str(&mut self, key: &str, value: &str) {
        let mut encoded = Vec::new();
        push_str(&mut encoded, value);
        self.replace(key, 8, &encoded);
    }

    fn replace_u32(&mut self, key: &str, value: u32) {
        self.replace(key, 4, &value.to_le_bytes());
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
        8 => {
            assert_eq!(count % 32, 0);
            let scale = 0x2E66_u16.to_le_bytes();
            (0..count / 32)
                .flat_map(|block| {
                    let mut bytes = Vec::with_capacity(34);
                    bytes.extend_from_slice(&scale);
                    for j in 0..32 {
                        let value = ((block * 7 + j + seed) % 31) as i8 - 15;
                        bytes.push(value as u8);
                    }
                    bytes
                })
                .collect()
        }
        30 => (0..count)
            .flat_map(|index| {
                let bits = f32_value(index, seed).to_bits();
                ((bits >> 16) as u16).to_le_bytes()
            })
            .collect(),
        40 => {
            assert_eq!(count % 64, 0);
            (0..count / 64)
                .flat_map(|block| {
                    let mut bytes = Vec::with_capacity(36);
                    // 0x38 = UE4M3 exp 7, man 0 -> 1.0 * 0.5 = 0.5 scale.
                    bytes.extend_from_slice(&[0x38, 0x38, 0x38, 0x38]);
                    for j in 0..32 {
                        let nibble = block.wrapping_mul(11).wrapping_add(j).wrapping_add(seed);
                        bytes.push((nibble % 256) as u8);
                    }
                    bytes
                })
                .collect()
        }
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
    kv.str("general.name", MINI_NAME);
    kv.str("tokenizer.ggml.model", "gpt2");
    kv.str("tokenizer.ggml.pre", "inkling2");
    let tokens: [&str; VOCAB] = [
        "<|pad|>",
        "a",
        "b",
        "c",
        "ping",
        "reply",
        " ",
        "!",
        "?",
        "1",
        "+",
        "=",
        "<|message_system|>",
        "<|message_user|>",
        "<|message_model|>",
        "<|eos|>",
    ];
    kv.str_array("tokenizer.ggml.tokens", &tokens);
    kv.str_array("tokenizer.ggml.merges", &[]);
    let types: [i32; VOCAB] = [3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 3, 3];
    kv.i32_array("tokenizer.ggml.token_type", &types);
    kv.u32("tokenizer.ggml.eos_token_id", 15);
    kv.u32("tokenizer.ggml.eot_token_id", 15);
    kv.u32("tokenizer.ggml.padding_token_id", 0);
    kv.u32("tokenizer.ggml.add_bos_token", 0);
    kv.u32("tokenizer.ggml.add_eos_token", 0);
    kv.str("tokenizer.chat_template", "{{ messages }}");

    kv.u32(&format!("{ARCHITECTURE}.block_count"), LAYERS as u32);
    kv.u32(&format!("{ARCHITECTURE}.context_length"), CONTEXT as u32);
    kv.u32(&format!("{ARCHITECTURE}.embedding_length"), HIDDEN as u32);
    kv.u32(&format!("{ARCHITECTURE}.feed_forward_length"), FFN as u32);
    kv.u32(
        &format!("{ARCHITECTURE}.expert_feed_forward_length"),
        FFN as u32,
    );
    kv.u32(&format!("{ARCHITECTURE}.expert_count"), EXPERTS as u32);
    kv.u32(
        &format!("{ARCHITECTURE}.expert_used_count"),
        EXPERTS_USED as u32,
    );
    kv.u32(&format!("{ARCHITECTURE}.loop.gate_rank"), GATE_RANK as u32);
    kv.u32(&format!("{ARCHITECTURE}.vocab_size"), VOCAB as u32);
    kv.u32(
        &format!("{ARCHITECTURE}.vocab_size_unpadded"),
        VOCAB_UNPADDED as u32,
    );
    kv.u32(
        &format!("{ARCHITECTURE}.attention.key_length"),
        HEAD_DIM as u32,
    );
    kv.u32(
        &format!("{ARCHITECTURE}.attention.value_length"),
        HEAD_DIM as u32,
    );
    kv.u32(
        &format!("{ARCHITECTURE}.attention.sliding_window"),
        SLIDING_WINDOW as u32,
    );
    kv.u32(&format!("{ARCHITECTURE}.shortconv.l_cache"), 4);
    kv.u32(&format!("{ARCHITECTURE}.attn_res.block_size"), 6);
    kv.u32(&format!("{ARCHITECTURE}.loop.start"), 6);
    kv.u32(&format!("{ARCHITECTURE}.loop.end"), 18);
    kv.u32(&format!("{ARCHITECTURE}.loop.count"), 3);
    kv.u32(&format!("{ARCHITECTURE}.loop.varying"), 0);
    kv.f32(
        &format!("{ARCHITECTURE}.attention.layer_norm_rms_epsilon"),
        1e-6,
    );
    kv.f32(&format!("{ARCHITECTURE}.expert_weights_scale"), 8.0);
    kv.f32(&format!("{ARCHITECTURE}.activation.situ_beta"), 4.0);
    kv.f32(&format!("{ARCHITECTURE}.activation.situ_linear_beta"), 25.0);
    kv.f32(&format!("{ARCHITECTURE}.final_logit_softcapping"), 30.0);
    kv.u32_array(
        &format!("{ARCHITECTURE}.attention.head_count"),
        &[Q_HEADS as u32; LAYERS],
    );
    kv.u32_array(
        &format!("{ARCHITECTURE}.attention.head_count_kv"),
        &[KV_HEADS as u32; LAYERS],
    );
    let pattern: Vec<u32> = (0..LAYERS).map(|layer| u32::from(layer % 6 != 5)).collect();
    kv.u32_array(
        &format!("{ARCHITECTURE}.attention.sliding_window_pattern"),
        &pattern,
    );
    kv
}

fn tiny_tensors() -> Vec<TensorSpec> {
    let q_dim = Q_HEADS * HEAD_DIM;
    let kv_dim = KV_HEADS * HEAD_DIM;
    let mut tensors = vec![
        tensor("token_embd.weight", &[HIDDEN, VOCAB], 8, 1),
        tensor("output.weight", &[HIDDEN, VOCAB], 0, 2),
        tensor("output_norm.weight", &[HIDDEN], 0, 3),
        tensor("token_embd_norm.weight", &[HIDDEN], 0, 4),
        tensor("output_res_query.weight", &[HIDDEN], 0, 5),
    ];
    for layer in 0..LAYERS {
        let seed = 10 + layer;
        let blk = |role: &str| format!("blk.{layer}.{role}");
        let global = layer % 6 == 5;
        tensors.push(tensor(
            &blk("attn_q.weight"),
            &[HIDDEN, q_dim],
            if layer == 0 { 8 } else { 0 },
            seed,
        ));
        tensors.push(tensor(
            &blk("attn_k.weight"),
            &[HIDDEN, kv_dim],
            0,
            seed + 1,
        ));
        tensors.push(tensor(
            &blk("attn_v.weight"),
            &[HIDDEN, kv_dim],
            0,
            seed + 2,
        ));
        tensors.push(tensor(
            &blk("attn_gate.weight"),
            &[HIDDEN, q_dim],
            0,
            seed + 3,
        ));
        tensors.push(tensor(
            &blk("attn_output.weight"),
            &[q_dim, HIDDEN],
            0,
            seed + 4,
        ));
        tensors.push(tensor(
            &blk("attn_sink_proj.weight"),
            &[HIDDEN, Q_HEADS],
            30,
            seed + 5,
        ));
        tensors.push(tensor(
            &blk("attn_q_clip.weight"),
            &[HEAD_DIM, Q_HEADS],
            0,
            seed + 6,
        ));
        if !global {
            tensors.push(tensor(&blk("attn_norm.weight"), &[HIDDEN], 0, seed + 7));
        }
        tensors.push(tensor(&blk("ffn_norm.weight"), &[HIDDEN], 0, seed + 8));
        tensors.push(tensor(
            &blk("ffn_gate_inp.weight"),
            &[HIDDEN, EXPERTS],
            0,
            seed + 9,
        ));
        tensors.push(tensor(&blk("exp_probs_b.bias"), &[EXPERTS], 0, seed + 10));
        tensors.push(tensor(
            &blk("ffn_gate_up_exps.weight"),
            &[2 * FFN, HIDDEN, EXPERTS],
            if layer == 0 { 40 } else { 0 },
            seed + 11,
        ));
        tensors.push(tensor(
            &blk("ffn_down_exps.weight"),
            &[FFN, HIDDEN, EXPERTS],
            if layer == 0 { 40 } else { 0 },
            seed + 12,
        ));
        if (6..18).contains(&layer) {
            for ctrl in ["q", "k", "v", "ffn"] {
                tensors.push(tensor(
                    &blk(&format!("loop_{ctrl}_ctrl_down.weight")),
                    &[2 * HIDDEN, GATE_RANK],
                    0,
                    seed + 13,
                ));
                tensors.push(tensor(
                    &blk(&format!("loop_{ctrl}_ctrl_forget.weight")),
                    &[GATE_RANK, HIDDEN],
                    0,
                    seed + 14,
                ));
                tensors.push(tensor(
                    &blk(&format!("loop_{ctrl}_ctrl_gain.weight")),
                    &[GATE_RANK, HIDDEN],
                    0,
                    seed + 15,
                ));
            }
        }
    }
    tensors
}

fn temp_gguf(tag: &str, kv: KvBlob, tensors: Vec<TensorSpec>) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "honkbox-inkling2-{}-{tag}.gguf",
        std::process::id()
    ));
    fs::write(&path, build_gguf(kv, tensors)).expect("write tiny synthetic GGUF");
    path
}

fn tiny_geometry(g: &Geometry) {
    assert_eq!(g.layers, LAYERS);
    assert_eq!(g.hidden, HIDDEN);
    assert_eq!(g.q_heads, Q_HEADS);
    assert_eq!(g.kv_heads, KV_HEADS);
    assert_eq!(g.head_dim, HEAD_DIM);
    assert_eq!(g.experts, EXPERTS);
    assert_eq!(g.experts_used, EXPERTS_USED);
    assert_eq!(g.vocab, VOCAB);
    assert_eq!(g.vocab_unpadded, VOCAB_UNPADDED);
    assert_eq!(g.global_layers, [5, 11, 17, 23]);
    assert_eq!(g.schedule().expect("schedule").visits.len(), 48);
}

#[test]
fn synthetic_mixed_quant_admission_and_tokenizer_tags() {
    let path = temp_gguf("admit", metadata(), tiny_tensors());
    let map = GgufMap::read(&path).expect("read tiny GGUF");
    let geometry = admit::admit(&map, &path).expect("admit mixed-quant tiny GGUF");
    tiny_geometry(&geometry);
    assert_eq!(
        admit::metadata_str(&map, "tokenizer.ggml.pre"),
        Some("inkling2")
    );
    assert_eq!(
        admit::metadata_u32(&map, "tokenizer.ggml.eos_token_id"),
        Some(15)
    );
    let counts = map
        .tensors()
        .values()
        .fold([0_usize; 4], |mut counts, tensor| {
            if let Some(slot) = admit::ADMITTED_DTYPES
                .iter()
                .position(|&dtype| dtype == tensor.dtype)
            {
                counts[slot] += 1;
            }
            counts
        });
    assert!(counts.iter().sum::<usize>() > 0);
    fs::remove_file(&path).ok();
}

#[test]
fn named_refusals_for_variant_arch_dtype_loop_and_placement() {
    let base = metadata();
    let tensors = tiny_tensors();

    let mut kv = KvBlob {
        bytes: base.bytes.clone(),
        count: base.count,
    };
    kv.replace_str("general.name", "inkling2-synthetic-tiny");
    let path = temp_gguf("uncensored", kv, tensors.clone());
    let map = GgufMap::read(&path).expect("read");
    let err = admit::admit(&map, &path).expect_err("uncensored must be refused");
    assert!(err.to_string().contains("uncensored"), "{err}");
    fs::remove_file(&path).ok();

    let mut kv = KvBlob {
        bytes: base.bytes.clone(),
        count: base.count,
    };
    kv.replace_str("general.architecture", "qwen4moe");
    let path = temp_gguf("arch", kv, tensors.clone());
    let map = GgufMap::read(&path).expect("read");
    let err = admit::admit(&map, &path).expect_err("other arch must be refused");
    assert!(err.to_string().contains("qwen4moe"), "{err}");
    fs::remove_file(&path).ok();

    let mut kv = KvBlob {
        bytes: base.bytes.clone(),
        count: base.count,
    };
    kv.replace_u32(&format!("{ARCHITECTURE}.loop.count"), 2);
    let path = temp_gguf("loop", kv, tensors.clone());
    let map = GgufMap::read(&path).expect("read");
    let err = admit::admit(&map, &path).expect_err("wrong loop count must be refused");
    assert!(err.to_string().contains("loop"), "{err}");
    fs::remove_file(&path).ok();

    let mut bad = tensors.clone();
    bad[0].dtype = 2; // F16 is not admitted
    let path = temp_gguf(
        "dtype",
        KvBlob {
            bytes: base.bytes.clone(),
            count: base.count,
        },
        bad,
    );
    let map = GgufMap::read(&path).expect("read");
    let err = admit::admit(&map, &path).expect_err("F16 must be refused");
    assert!(err.to_string().contains("dtype 2"), "{err}");
    fs::remove_file(&path).ok();

    let err = Placement::parse("bogus").expect_err("unknown placement");
    assert!(
        err.to_string().contains("HONKBOX_ASH_INKLING2_PLACEMENT"),
        "{err}"
    );
    if let Ok(cpu_device) = VulkanDevice::headless_cpu_only() {
        let path = temp_gguf("placement", base, tensors);
        let map = GgufMap::read(&path).expect("read");
        let err = Inkling2Model::load(&path, &map, Arc::new(cpu_device), Placement::Gpu)
            .expect_err("GPU placement on CPU device must refuse, never fall back");
        assert!(err.to_string().contains("CPU-only"), "{err}");
        fs::remove_file(&path).ok();
    } else {
        fs::remove_file(temp_gguf("placement", base, tensors)).ok();
    }
}

/// Optional real-header admission check; set `HONKBOX_INKLING2_MINI_GGUF`
/// to the pinned 17.6 GB `Inkling-2-Mini-UD-Q4_K_XL.gguf` path. Reads the
/// header only (no tensor payload materialization).
#[test]
fn real_mini_header_admission_when_available() {
    let Ok(path) = std::env::var("HONKBOX_INKLING2_MINI_GGUF") else {
        return;
    };
    let path = Path::new(&path);
    if !path.exists() {
        return;
    }
    let map = GgufMap::read(path).expect("read pinned Mini GGUF header");
    assert_eq!(map.len(), 744);
    let mut counts = std::collections::BTreeMap::new();
    for tensor in map.tensors().values() {
        *counts.entry(tensor.dtype).or_insert(0_usize) += 1;
    }
    assert_eq!(counts.get(&0), Some(&518));
    assert_eq!(counts.get(&8), Some(&154));
    assert_eq!(counts.get(&30), Some(&32));
    assert_eq!(counts.get(&40), Some(&40));
    assert_eq!(admit::metadata_str(&map, "general.name"), Some(MINI_NAME));
    assert_eq!(
        admit::metadata_str(&map, "tokenizer.ggml.pre"),
        Some("inkling2")
    );
    assert_eq!(
        admit::metadata_u32(&map, "tokenizer.ggml.eos_token_id"),
        Some(200_006)
    );
    let geometry = admit::admit_mini(&map, path).expect("admit real Mini geometry");
    assert_eq!(geometry.hidden, 2304);
    assert_eq!(geometry.experts, 128);
    assert_eq!(geometry.experts_used, 8);
    assert_eq!(geometry.schedule().expect("schedule").visits.len(), 48);
    assert_eq!(
        std::fs::metadata(path).expect("stat").len(),
        admit::MINI_BYTES
    );
    assert_eq!(MINI_SHA256.len(), 64);
}

/// Real-weight I-A1 load smoke, opt-in via `HONKBOX_INKLING2_MINI_LOAD_SMOKE=1`
/// and `HONKBOX_INKLING2_MINI_GGUF=<pinned 17.6 GB GGUF>`.
/// Exercises `admit_mini`, mixed Q8_0/NVFP4/BF16/F32 loading, tokenizer
/// construction and exact `StateBytes` without running the numerical forward.
#[test]
fn real_mini_cpu_load_smoke_when_enabled() {
    if std::env::var("HONKBOX_INKLING2_MINI_LOAD_SMOKE").as_deref() != Ok("1") {
        return;
    }
    let Ok(path) = std::env::var("HONKBOX_INKLING2_MINI_GGUF") else {
        return;
    };
    let path = Path::new(&path);
    let map = GgufMap::read(path).expect("read real Mini header");
    let device = Arc::new(VulkanDevice::headless().expect("Vulkan device"));
    let model = Inkling2Model::load(path, &map, device, Placement::Cpu)
        .expect("load real Mini on CPU placement");
    let state = model.state_bytes().expect("real Mini state bytes");
    assert!(state.kv_bytes > 0 && state.recurrent_bytes > 0);
    assert_eq!(state.vram_bytes, 0);
    assert!(state.ram_bytes > state.kv_bytes);
    let prompt = model
        .tokenizer
        .tokenizer
        .encode_with_specials("ping", 4096)
        .expect("tokenize real Mini prompt");
    assert!(!prompt.ids.is_empty());
    let vocab = model.geometry.vocab_unpadded;
    let mut session = Inkling2Session::new(Arc::new(model)).expect("real Mini session");
    let mut logits = Vec::new();
    for &token in prompt.ids.iter().take(1) {
        logits = session.advance(token).expect("real Mini prompt prefill");
    }
    assert_eq!(logits.len(), vocab);
    assert!(logits.iter().all(|value| value.is_finite()));
    let sampled = logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(id, &score)| (u32::try_from(id).expect("vocab fits u32"), score))
        .expect("argmax");
    eprintln!(
        "real-mini-smoke: placement=cpu kv={} recurrent={} ram={} vram={} prompt_tokens={} sampled={:?}",
        state.kv_bytes,
        state.recurrent_bytes,
        state.ram_bytes,
        state.vram_bytes,
        prompt.ids.len(),
        sampled
    );
}
