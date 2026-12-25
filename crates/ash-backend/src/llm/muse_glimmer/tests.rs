//! Synthetic 52-layer GGUF fixtures and pinned state/refusal proofs for
//! `muse_glimmer`: real header key names, real SWA-4 rhythm, deterministic
//! greedy decode on a device-bound pipeline, and named admission errors.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::needless_pass_by_value,
    clippy::too_many_lines
)] // ponytail: synthetic fixture constants fits usize/f32/u32

use super::*;
use crate::checkpoint::fixture::{
    Kv, Scratch, Tensor, kv_f32, kv_str, kv_str_array, kv_u32, kv_u32_array, tensor, write_gguf,
};
use crate::device::VulkanDevice;
use crate::llm::AshLlmPipeline;
use honkbox_llm_worker::{ChatMessage, ChatRequest, LlmPipeline, Role};
use std::sync::Arc;

const HIDDEN: usize = 8;
const FFN: usize = 12;
const HEADS: usize = 2;
const KV_HEADS: usize = 1;
const HEAD_DIM: usize = 4;
const VOCAB: usize = 16;
const CONTEXT: usize = 64;
const SLIDING_WINDOW: usize = 3;

const TOKENS: [&str; VOCAB] = [
    "<|begin_of_text|>",
    "<|end_of_text|>",
    "<|eot_id|>",
    "<|start|>",
    "<|message|>",
    "<|eom|>",
    "The",
    " capital",
    " of",
    " France",
    " is",
    " water",
    " 2",
    " +",
    " 4",
    " .",
];

fn values(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(17);
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 40) as f32 / 16_777_215.0 - 0.5) * 0.25
        })
        .collect()
}

fn f32_tensor(name: &str, dims: &[usize], seed: u64) -> Tensor {
    let payload = values(dims.iter().product(), seed)
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let dims: Vec<u64> = dims.iter().map(|&d| d as u64).collect();
    tensor(name, &dims, 0, payload)
}

fn tiny_geometry() -> MuseGlimmerGeometry {
    let mut swa_pattern = [false; REQUIRED_LAYERS];
    for (index, flag) in swa_pattern.iter_mut().enumerate() {
        *flag = index % 4 != 3;
    }
    MuseGlimmerGeometry {
        layers: REQUIRED_LAYERS,
        context: CONTEXT,
        hidden: HIDDEN,
        ffn: FFN,
        heads: HEADS,
        kv_heads: KV_HEADS,
        head_dim: HEAD_DIM,
        rms_eps: 1e-5,
        rope_freq_base: 10_000.0,
        final_logit_softcapping: 20.0,
        logit_scale: 0.5,
        sliding_window: SLIDING_WINDOW,
        vocab: VOCAB,
        swa_pattern,
    }
}

fn swa_pattern_u32() -> Vec<u32> {
    (0..REQUIRED_LAYERS)
        .map(|i| u32::from(i % 4 != 3))
        .collect()
}

fn kvs_for(architecture: &str, block_count: u32, pattern: &[u32], pre: &str) -> Vec<Kv> {
    let key = |field: &str| format!("{architecture}.{field}");
    vec![
        kv_str("general.architecture", architecture),
        kv_str("general.name", "Synthetic-Muse-Glimmer-52"),
        kv_u32(&key("block_count"), block_count),
        kv_u32(&key("context_length"), CONTEXT as u32),
        kv_u32(&key("embedding_length"), HIDDEN as u32),
        kv_u32(&key("feed_forward_length"), FFN as u32),
        kv_u32(&key("attention.head_count"), HEADS as u32),
        kv_u32(&key("attention.head_count_kv"), KV_HEADS as u32),
        kv_u32(&key("attention.key_length"), HEAD_DIM as u32),
        kv_u32(&key("attention.value_length"), HEAD_DIM as u32),
        kv_f32(&key("attention.layer_norm_rms_epsilon"), 1e-5),
        kv_f32(&key("rope.freq_base"), 10_000.0),
        kv_f32(&key("final_logit_softcapping"), 20.0),
        kv_f32(&key("logit_scale"), 0.5),
        kv_u32(&key("attention.sliding_window"), SLIDING_WINDOW as u32),
        kv_u32_array(&key("attention.sliding_window_pattern"), pattern),
        kv_str("tokenizer.ggml.model", "gpt2"),
        kv_str("tokenizer.ggml.pre", pre),
        kv_u32("tokenizer.ggml.bos_token_id", 0),
        kv_u32("tokenizer.ggml.eos_token_id", 1),
        kv_u32("tokenizer.ggml.eot_token_id", 2),
        kv_u32("tokenizer.ggml.add_bos_token", 1),
        kv_u32("tokenizer.ggml.add_eos_token", 0),
        kv_u32("tokenizer.ggml.add_space_prefix", 0),
        kv_str_array("tokenizer.ggml.tokens", &TOKENS),
        kv_str_array("tokenizer.ggml.merges", &[]),
    ]
}

fn common_kvs() -> Vec<Kv> {
    kvs_for(
        ARCHITECTURE,
        REQUIRED_LAYERS as u32,
        &swa_pattern_u32(),
        "llama4",
    )
}

fn common_tensors() -> Vec<Tensor> {
    let q_w = HEADS * HEAD_DIM;
    let kv_w = KV_HEADS * HEAD_DIM;
    let mut tensors = vec![
        f32_tensor("token_embd.weight", &[HIDDEN, VOCAB], 1),
        f32_tensor("output.weight", &[HIDDEN, VOCAB], 2),
        f32_tensor("output_norm.weight", &[HIDDEN], 3),
    ];
    for il in 0..REQUIRED_LAYERS {
        let p = |role: &str| format!("blk.{il}.{role}");
        let seed = (il as u64 + 1) * 100;
        tensors.push(f32_tensor(&p("attn_norm.weight"), &[HIDDEN], seed + 1));
        tensors.push(f32_tensor(
            &p("post_attention_norm.weight"),
            &[HIDDEN],
            seed + 2,
        ));
        tensors.push(f32_tensor(&p("attn_q.weight"), &[HIDDEN, q_w], seed + 3));
        tensors.push(f32_tensor(&p("attn_k.weight"), &[HIDDEN, kv_w], seed + 4));
        tensors.push(f32_tensor(&p("attn_v.weight"), &[HIDDEN, kv_w], seed + 5));
        tensors.push(f32_tensor(&p("attn_q_norm.weight"), &[HEAD_DIM], seed + 6));
        tensors.push(f32_tensor(&p("attn_k_norm.weight"), &[HEAD_DIM], seed + 7));
        tensors.push(f32_tensor(&p("attn_gate.weight"), &[HIDDEN, q_w], seed + 8));
        tensors.push(f32_tensor(
            &p("attn_output.weight"),
            &[q_w, HIDDEN],
            seed + 9,
        ));
        tensors.push(f32_tensor(&p("ffn_norm.weight"), &[HIDDEN], seed + 10));
        tensors.push(f32_tensor(&p("post_ffw_norm.weight"), &[HIDDEN], seed + 11));
        tensors.push(f32_tensor(&p("ffn_gate.weight"), &[HIDDEN, FFN], seed + 12));
        tensors.push(f32_tensor(&p("ffn_up.weight"), &[HIDDEN, FFN], seed + 13));
        tensors.push(f32_tensor(&p("ffn_down.weight"), &[FFN, HIDDEN], seed + 14));
    }
    tensors
}

fn fixture(kvs: Vec<Kv>, tensors: Vec<Tensor>) -> Scratch {
    let scratch = Scratch::new("muse-glimmer");
    write_gguf(&scratch.path, &kvs, &tensors);
    scratch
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

#[test]
fn real_header_geometry_matches_captured_30b_manifest() {
    let g = REAL_GEOMETRY;
    assert_eq!(g.layers, 52);
    assert_eq!(g.context, 1_048_576);
    assert_eq!(g.hidden, 6656);
    assert_eq!(g.ffn, 19_968);
    assert_eq!((g.heads, g.kv_heads, g.head_dim), (32, 2, 128));
    assert!((g.rms_eps - 1e-5).abs() < 1e-9);
    assert!((g.rope_freq_base - 500_000.0).abs() < 1e-3);
    assert!((g.logit_scale - 0.196_116_14).abs() < 1e-6);
    assert!((g.final_logit_softcapping - 20.0).abs() < 1e-6);
    assert_eq!(g.sliding_window, 2048);
    assert_eq!(g.vocab, 202_048);
    assert_eq!(
        g.swa_pattern.iter().filter(|&&flag| flag).count(),
        39,
        "3:1 SWA-4 rhythm over 52 layers"
    );
    assert!(!g.swa_pattern[3] && !g.swa_pattern[51] && g.swa_pattern[0]);
    assert!(g.is_real_header());
}

#[test]
fn state_bytes_are_pinned_and_swa_prunes_to_window() {
    let g = tiny_geometry();
    assert_eq!(g.swa_pattern.iter().filter(|&&s| s).count(), 39);
    let mut state = MuseGlimmerState::new(&g);
    assert_eq!(state.len(), 0);
    assert_eq!(state.kv_bytes(), 0);
    for len in 1..=6 {
        for layer in &mut state.layers {
            layer.k.extend(vec![0.25; g.kv_width()]);
            layer.v.extend(vec![0.5; g.kv_width()]);
            if let Some(window) = layer.window
                && layer.k.len() > window * g.kv_width()
            {
                let keep = window * g.kv_width();
                layer.k.drain(..layer.k.len() - keep);
                layer.v.drain(..layer.v.len() - keep);
            }
        }
        state.len += 1;
        let swa_layers = g.swa_pattern.iter().filter(|&&s| s).count();
        let full_layers = REQUIRED_LAYERS - swa_layers;
        let kept_tokens = len.min(g.sliding_window) * swa_layers + len * full_layers;
        assert_eq!(
            state.kv_bytes(),
            kept_tokens * 2 * g.kv_width() * std::mem::size_of::<f32>(),
            "len {len}"
        );
    }
    let real_kv_per_token = REQUIRED_LAYERS * 2 * REAL_GEOMETRY.kv_width() * 4;
    assert_eq!(real_kv_per_token, 52 * 2 * 256 * 4);
}

#[test]
fn synthetic_52_layer_pipeline_greedy_decode_is_deterministic() {
    let Some(device) = device() else { return };
    let scratch = fixture(common_kvs(), common_tensors());
    let pipeline =
        AshLlmPipeline::load(&scratch.path, device).expect("load synthetic muse-glimmer");
    let req = ChatRequest {
        messages: vec![ChatMessage {
            role: Role::User,
            content: "The capital of France is".to_owned(),
            ..ChatMessage::default()
        }],
        max_tokens: Some(4),
        temperature: Some(0.0),
        seed: Some(42),
        ..ChatRequest::default()
    };
    let first = pipeline.complete(&req).expect("first complete");
    let second = pipeline.complete(&req).expect("second complete");
    assert_eq!(first.prompt_tokens, 8, "BOS + synthetic byte-BPE pieces");
    assert_eq!(first.tokens, second.tokens);
    assert_eq!(first.text, second.text);
    assert_eq!(first.tokens, 4);
    let dump = pipeline
        .logits_topk("The capital of France is", 1, 4)
        .expect("logits_topk");
    let ids: Vec<u32> = dump.steps.iter().map(|step| step.sampled).collect();
    assert_eq!(ids.len(), 4);
    assert!(ids.iter().all(|&id| (id as usize) < VOCAB));
}

#[test]
fn non_52_layer_header_is_a_named_refusal() {
    let scratch = fixture(
        kvs_for(ARCHITECTURE, 51, &swa_pattern_u32(), "llama4"),
        common_tensors(),
    );
    let Some(device) = device() else { return };
    let error = load(&scratch.path, &device).expect_err("51 layers must be refused");
    let LlmError::Load(text) = error else {
        panic!("expected LlmError::Load, got {error:?}");
    };
    assert!(text.contains("51"), "{text}");
    assert!(text.contains("expected 52"), "{text}");
}

#[test]
fn wrong_tensor_geometry_is_a_named_refusal() {
    let mut tensors = common_tensors();
    tensors[0] = f32_tensor("token_embd.weight", &[HIDDEN, VOCAB + 1], 1);
    let scratch = fixture(common_kvs(), tensors);
    let Some(device) = device() else { return };
    let error = load(&scratch.path, &device).expect_err("wrong vocab width must be refused");
    let LlmError::Load(text) = error else {
        panic!("expected LlmError::Load, got {error:?}");
    };
    assert!(text.contains("output.weight"), "{text}");
    assert!(text.contains("expected [8, 17]"), "{text}");
}

#[test]
fn wrong_swa_pattern_length_is_a_named_refusal() {
    let scratch = fixture(
        kvs_for(
            ARCHITECTURE,
            REQUIRED_LAYERS as u32,
            &[1, 1, 1, 0],
            "llama4",
        ),
        common_tensors(),
    );
    let Some(device) = device() else { return };
    let error = load(&scratch.path, &device).expect_err("short SWA pattern must be refused");
    let LlmError::Load(text) = error else {
        panic!("expected LlmError::Load, got {error:?}");
    };
    assert!(text.contains("sliding_window_pattern"), "{text}");
    assert!(text.contains("expected 52"), "{text}");
}

#[test]
fn wrong_tokenizer_pre_is_a_named_refusal() {
    let scratch = fixture(
        kvs_for(
            ARCHITECTURE,
            REQUIRED_LAYERS as u32,
            &swa_pattern_u32(),
            "qwen35",
        ),
        common_tensors(),
    );
    let Some(device) = device() else { return };
    let error = load(&scratch.path, &device).expect_err("wrong pre must be refused");
    let LlmError::Load(text) = error else {
        panic!("expected LlmError::Load, got {error:?}");
    };
    assert!(text.contains("llama4") || text.contains("gpt2"), "{text}");
}
