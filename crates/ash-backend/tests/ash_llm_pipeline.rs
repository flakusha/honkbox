//! End-to-end `AshLlmPipeline` tests over a generated synthetic `qwen35` GGUF.
//!
//! The fixture is a tiny dense Qwen3.5 reference bundle (hidden 8, two heads,
//! four blocks in the real 3:1 GDN/attention rhythm) written through a local
//! GGUF writer with deterministic LCG weights and a self-contained Unigram
//! tokenizer bundle. No model is downloaded and no real weights are used.
#![cfg(feature = "ash-llm")]
// Generated fixture: tiny integer shapes cast to ggml scalar fields and exact
// float comparisons against the same deterministic weights.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::float_cmp
)]
#![allow(clippy::too_many_lines)] // one fixture writer plus the pipeline contract table
use honkbox_ash_backend::device::VulkanDevice;
use honkbox_ash_backend::llm::qwen35::loader::{self, TOKENIZER_ASSET_KEY, TOKENIZER_METADATA_KEY};
use honkbox_ash_backend::llm::{AshLlmPipeline, PrefixCacheStats, qwen35};

use honkbox_llm_worker::{ChatMessage, ChatRequest, LlmError, LlmPipeline, RequestCancel, Role};
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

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
// EOS is the lowest id so an all-zero head ties every logit and the
// lower-id tie-break selects it.
const HIDDEN: usize = 8;
const HEAD_DIM: usize = 4;
const FFN: usize = 16;
const LAYERS: usize = 4;
const CONTEXT: usize = 64;
/// `<|user_start|>` + `hello` + `<|user_end|>` + `<|eos|>` (template suffix).
const PROMPT_TOKENS: usize = 8;

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let stem = format!("honkbox-ash-llm-{label}-{}-{stamp}", std::process::id());
        for attempt in 0..64u32 {
            let dir = honkbox_residency::bucket_dir("ash-tests")
                .expect("tmp bucket")
                .join(format!("{stem}-{attempt}"));
            if fs::create_dir(&dir).is_ok() {
                return Self(dir);
            }
        }
        panic!("no unique temp directory for {label}");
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

struct Tensor {
    name: String,
    dims: Vec<usize>,
    dtype: u32,
    values: Vec<f32>,
}

fn tensor(name: &str, dims: &[usize], values: Vec<f32>) -> Tensor {
    Tensor {
        name: name.to_owned(),
        dims: dims.to_vec(),
        dtype: 0,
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

    /// A file-major `[out, in]` matrix scaled by its input width.
    fn matrix(&mut self, input: usize, output: usize) -> Vec<f32> {
        let scale = 0.5 / (input as f32).sqrt();
        (0..input * output).map(|_| self.next(scale)).collect()
    }
}

/// What the fixture writer varies between scenarios.
struct Fixture {
    /// Untied output head rows in file order (`[vocab, hidden]`); empty = random.
    output_head: Vec<f32>,
    /// Drop the tokenizer bundle keys.
    without_tokenizer: bool,
    /// Override `general.architecture`.
    architecture: &'static str,
    /// Force `output.weight` to this ggml dtype (payload stays F32).
    output_dtype: u32,
}

impl Default for Fixture {
    fn default() -> Self {
        Self {
            output_head: Vec::new(),
            without_tokenizer: false,
            architecture: "qwen35",
            output_dtype: 0,
        }
    }
}

fn vocab() -> usize {
    SPECIALS.len() + WORDS.len()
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
    let mut kvs = vec![
        kv_str("general.architecture", fixture.architecture),
        kv_u32("qwen35.block_count", LAYERS as u32),
        kv_u32("qwen35.context_length", CONTEXT as u32),
        kv_u32("qwen35.embedding_length", HIDDEN as u32),
        kv_u32("qwen35.feed_forward_length", FFN as u32),
        kv_u32("qwen35.attention.head_count", (HIDDEN / HEAD_DIM) as u32),
        kv_u32("qwen35.attention.head_count_kv", 1),
        kv_u32("qwen35.attention.key_length", HEAD_DIM as u32),
        kv_f32("qwen35.rope.freq_base", 10_000.0),
        kv_f32("qwen35.attention.layer_norm_rms_epsilon", 1e-6),
        kv_u32("qwen35.ssm.conv_kernel", 4),
        kv_u32("qwen35.full_attention_interval", 4),
        kv_u32("qwen35.rope.dimension_count", HEAD_DIM as u32),
    ];
    if !fixture.without_tokenizer {
        let (asset, metadata) = tokenizer_json();
        kvs.push(kv_str(TOKENIZER_ASSET_KEY, &asset));
        kvs.push(kv_str(TOKENIZER_METADATA_KEY, &metadata));
    }
    let mut rng = Lcg(0x5eed);
    let mut tensors: Vec<Tensor> = Vec::new();
    let embedding = rng.matrix(HIDDEN, vocab());
    tensors.push(tensor("token_embd.weight", &[HIDDEN, vocab()], embedding));
    for index in 0..LAYERS {
        let attention = (index + 1) % 4 == 0;
        let prefix = format!("blk.{index}.");
        let mut add = |role: &str, dims: &[usize], values: Vec<f32>| {
            tensors.push(tensor(&format!("{prefix}{role}"), dims, values));
        };
        add("attn_norm.weight", &[HIDDEN], vec![1.0; HIDDEN]);
        add("post_attention_norm.weight", &[HIDDEN], vec![1.0; HIDDEN]);
        if attention {
            add(
                "attn_qkv.weight",
                &[HIDDEN, HIDDEN + 2 * HEAD_DIM],
                rng.matrix(HIDDEN, HIDDEN + 2 * HEAD_DIM),
            );
            add(
                "attn_gate.weight",
                &[HIDDEN, HIDDEN],
                rng.matrix(HIDDEN, HIDDEN),
            );
            add("attn_q_norm.weight", &[HEAD_DIM], vec![1.0; HEAD_DIM]);
            add("attn_k_norm.weight", &[HEAD_DIM], vec![1.0; HEAD_DIM]);
            add(
                "attn_out.weight",
                &[HIDDEN, HIDDEN],
                rng.matrix(HIDDEN, HIDDEN),
            );
        } else {
            add(
                "ssm_qkv.weight",
                &[HIDDEN, 3 * HIDDEN],
                rng.matrix(HIDDEN, 3 * HIDDEN),
            );
            add(
                "ssm_conv1d.weight",
                &[4, 3 * HIDDEN],
                (0..4 * 3 * HIDDEN).map(|_| rng.next(0.25)).collect(),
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
            // Loader-required per-head GDN scalars (loader.rs gdn_layer);
            // zeroed so the fixture stays deterministic and finite.
            add("ssm_a", &[HIDDEN / HEAD_DIM], vec![0.0; HIDDEN / HEAD_DIM]);
            add(
                "ssm_dt.bias",
                &[HIDDEN / HEAD_DIM],
                vec![0.0; HIDDEN / HEAD_DIM],
            );
        }
        add("ffn_gate.weight", &[HIDDEN, FFN], rng.matrix(HIDDEN, FFN));
        add("ffn_up.weight", &[HIDDEN, FFN], rng.matrix(HIDDEN, FFN));
        add("ffn_down.weight", &[FFN, HIDDEN], rng.matrix(FFN, HIDDEN));
    }
    tensors.push(tensor("output_norm.weight", &[HIDDEN], vec![1.0; HIDDEN]));
    let head = if fixture.output_head.is_empty() {
        rng.matrix(HIDDEN, vocab())
    } else {
        fixture.output_head.clone()
    };
    let mut output = tensor("output.weight", &[HIDDEN, vocab()], head);
    output.dtype = fixture.output_dtype;
    tensors.push(output);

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
        bytes.u32(entry.dtype);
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
    let path = dir.0.join("model.gguf");
    fs::write(&path, &bytes.0).expect("fixture write");
    path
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

/// Write + load a pipeline; `None` when no Vulkan environment is usable.
fn load(dir: &TempDir, fixture: &Fixture) -> Option<(Arc<AshLlmPipeline>, PathBuf)> {
    let path = write_fixture(dir, fixture);
    let pipeline = AshLlmPipeline::load(&path, device()?).expect("pipeline loads");
    Some((Arc::new(pipeline), path))
}

fn request(max_tokens: u32, temperature: f32) -> ChatRequest {
    ChatRequest {
        messages: vec![ChatMessage {
            role: Role::User,
            content: "hello".to_owned(),
            ..ChatMessage::default()
        }],
        max_tokens: Some(max_tokens),
        temperature: Some(temperature),
        seed: Some(42),
        ..ChatRequest::default()
    }
}

fn stream_pieces(pipeline: &AshLlmPipeline, req: &ChatRequest) -> (Vec<String>, String) {
    let mut pieces = Vec::new();
    let response = pipeline
        .complete_stream(req, &mut |piece| pieces.push(piece.to_owned()))
        .expect("stream completes");
    (pieces, response.text)
}

#[test]
fn ash_llm_complete_and_stream_agree_and_are_deterministic() {
    let dir = TempDir::new("agree");
    let Some((pipeline, _)) = load(&dir, &Fixture::default()) else {
        return;
    };
    assert_eq!(pipeline.backend_id(), "ash-llm");
    assert_eq!(pipeline.vocab(), vocab());
    let req = request(4, 0.0);
    let first = pipeline.complete(&req).expect("complete");
    let second = pipeline.complete(&req).expect("complete");
    assert_eq!(first.text, second.text);
    assert_eq!(first.tokens, second.tokens);
    assert_eq!(first.backend_id, "ash-llm");
    assert_eq!(first.prompt_tokens as usize, PROMPT_TOKENS);
    assert_eq!(first.tokens, 4, "no EOS in a random-weight fixture");
    assert_eq!(first.tool_calls.len(), 0);
    let (pieces, streamed) = stream_pieces(&pipeline, &req);
    assert_eq!(streamed, first.text);
    assert_eq!(pieces.len(), 4, "one piece per generated token");
    assert_eq!(pieces.concat(), first.text);
    let known: Vec<&str> = SPECIALS.iter().chain(WORDS.iter()).copied().collect();
    for piece in &pieces {
        assert!(
            known.contains(&piece.as_str()),
            "piece {piece:?} is a vocabulary token"
        );
    }
    let seeded = request(4, 0.7);
    let (a, _) = stream_pieces(&pipeline, &seeded);
    let (b, _) = stream_pieces(&pipeline, &seeded);
    assert_eq!(a, b, "a fixed seed reproduces the sampled pieces");
}

#[test]
fn ash_llm_logit_dump_matches_reference_math_and_is_deterministic() {
    let dir = TempDir::new("logits");
    let Some((pipeline, path)) = load(&dir, &Fixture::default()) else {
        return;
    };
    let dump = pipeline.logits_topk("hello", 5, 3).expect("dump");
    let again = pipeline.logits_topk("hello", 5, 3).expect("dump");
    assert_eq!(dump.backend_id, "ash-llm");
    assert_eq!(dump.n_vocab as usize, vocab());
    assert_eq!(dump.prompt_tokens as usize, 5);
    assert_eq!(dump.steps.len(), 3);
    let flatten = |dump: &honkbox_llm_worker::LogitsDump| -> Vec<(u32, u32)> {
        dump.steps
            .iter()
            .flat_map(|step| {
                std::iter::once((step.sampled, 0))
                    .chain(step.top_k.iter().map(|&(id, logit)| (id, logit.to_bits())))
            })
            .collect()
    };
    assert_eq!(flatten(&dump), flatten(&again));
    for step in &dump.steps {
        assert_eq!(step.top_k.len(), 5);
        assert!(step.top_k.windows(2).all(|pair| {
            pair[0].1 > pair[1].1 || (pair[0].1 == pair[1].1 && pair[0].0 < pair[1].0)
        }));
        assert_eq!(step.sampled, step.top_k[0].0);
    }
    // Independent path: full prefill through the public reference math.
    let (model, tokenizer) = loader::load(&path).expect("model loads");
    let ids = tokenizer
        .tokenizer
        .encode("hello", CONTEXT)
        .expect("encode")
        .ids;
    let reference = qwen35::logits(
        &ids,
        &vec![true; ids.len()],
        &model.geometry,
        &model.weights,
    )
    .expect("reference logits");
    let row = &reference[(ids.len() - 1) * vocab()..];
    let mut ranked: Vec<(u32, f32)> = row
        .iter()
        .enumerate()
        .map(|(id, &logit)| (id as u32, logit))
        .collect();
    ranked.sort_by(|left, right| right.1.total_cmp(&left.1).then(left.0.cmp(&right.0)));
    ranked.truncate(5);
    let tolerance = 1e-5
        * ranked
            .iter()
            .fold(1.0_f32, |max, (_, logit)| max.max(logit.abs()));
    for ((want_id, want), (got_id, got)) in ranked.iter().zip(&dump.steps[0].top_k) {
        assert_eq!(want_id, got_id);
        assert!((want - got).abs() <= tolerance, "{want} vs {got}");
    }
}

#[test]
fn ash_llm_cancel_and_abort_stop_generation_at_the_next_checkpoint() {
    let dir = TempDir::new("cancel");
    let Some((pipeline, _)) = load(&dir, &Fixture::default()) else {
        return;
    };
    let req = request(6, 0.0);
    let cancel = RequestCancel::new();
    let mut seen = Vec::new();
    let cancel_from_sink = cancel.clone();
    let err = pipeline
        .complete_stream_cancellable(
            &req,
            &mut |piece| {
                seen.push(piece.to_owned());
                cancel_from_sink.cancel();
            },
            &cancel,
        )
        .expect_err("cancelled streams never complete");
    assert!(matches!(err, LlmError::Cancelled), "{err}");
    assert_eq!(seen.len(), 1, "exactly the piece emitted before cancel");

    let mut aborted = Vec::new();
    let err = pipeline
        .complete_stream(&req, &mut |piece| {
            aborted.push(piece.to_owned());
            pipeline.abort();
        })
        .expect_err("abort stops the in-flight stream");
    assert!(matches!(err, LlmError::Cancelled), "{err}");
    assert_eq!(aborted.len(), 1);

    let mut untouched = Vec::new();
    let err = pipeline
        .complete_stream_cancellable(&req, &mut |piece| untouched.push(piece.to_owned()), &cancel)
        .expect_err("pre-cancelled request");
    assert!(matches!(err, LlmError::Cancelled));
    assert_eq!(untouched.len(), 0);

    // The pipeline still serves after aborts; a new request is unaffected.
    let (pieces, _) = stream_pieces(&pipeline, &request(2, 0.0));
    assert_eq!(pieces.len(), 2);
}

#[test]
fn ash_llm_eos_head_stops_before_emitting_anything() {
    let dir = TempDir::new("eos");
    // An all-zero head ties every logit at 0; the lower-id tie-break then
    // selects EOS (the lowest id), so the first step ends generation.
    let fixture = Fixture {
        output_head: vec![0.0; HIDDEN * vocab()],
        ..Fixture::default()
    };
    let path = write_fixture(&dir, &fixture);
    let Some(device) = device() else { return };
    let pipeline = AshLlmPipeline::load(&path, device).expect("pipeline loads");
    let response = pipeline.complete(&request(6, 0.0)).expect("complete");
    assert_eq!(response.text, "");
    assert_eq!(response.tokens, 0);
    assert_eq!(response.prompt_tokens as usize, PROMPT_TOKENS);
    let mut pieces = Vec::new();
    let streamed = pipeline
        .complete_stream(&request(6, 0.0), &mut |piece| pieces.push(piece.to_owned()))
        .expect("stream");
    assert_eq!(streamed.text, "");
    assert_eq!(pieces.len(), 0);
    let dump = pipeline.logits_topk("hello", 3, 4).expect("dump");
    assert!(
        dump.steps.is_empty(),
        "EOG ends the dump before the first step"
    );
    assert_eq!(dump.prompt_tokens as usize, 5);
}

#[test]
fn ash_llm_loader_names_missing_tokenizer_foreign_architecture_and_q6_k() {
    let dir = TempDir::new("loader");
    let Some(device) = device() else { return };
    for (label, fixture, needle) in [
        (
            "tokenizer",
            Fixture {
                without_tokenizer: true,
                ..Fixture::default()
            },
            "no tokenizer",
        ),
        (
            "architecture",
            Fixture {
                architecture: "llama",
                ..Fixture::default()
            },
            "is not 'qwen35'",
        ),
        (
            "q6k",
            Fixture {
                output_dtype: 14,
                ..Fixture::default()
            },
            "not a multiple",
        ),
    ] {
        let path = write_fixture(&dir, &fixture);
        let err = AshLlmPipeline::load(&path, Arc::clone(&device)).expect_err(label);
        let LlmError::Load(message) = &err else {
            panic!("{label}: expected Load, got {err:?}");
        };
        assert!(message.contains(needle), "{label}: {message}");
    }
}

#[test]
fn ash_llm_rejects_unsupported_requests_before_any_decode() {
    let dir = TempDir::new("reject");
    let Some((pipeline, _)) = load(&dir, &Fixture::default()) else {
        return;
    };
    let mut tools = request(2, 0.0);
    tools.tools_json = Some("[]".to_owned());
    let err = pipeline.complete(&tools).expect_err("tools are rejected");
    assert!(matches!(&err, LlmError::InvalidRequest(message) if message.contains("tools_json")));

    let overflow = pipeline
        .complete(&request(CONTEXT as u32, 0.0))
        .expect_err("context");
    assert!(matches!(overflow, LlmError::Context(_)), "{overflow}");

    let empty = pipeline.logits_topk("", 3, 2).expect_err("empty prompt");
    assert!(matches!(empty, LlmError::InvalidRequest(_)));
    let zero = pipeline.logits_topk("hello", 0, 2).expect_err("top_k 0");
    assert!(matches!(zero, LlmError::InvalidRequest(_)));
}

#[test]
fn ash_llm_pipeline_is_bound_to_the_requested_device() {
    let dir = TempDir::new("device");
    let path = write_fixture(&dir, &Fixture::default());
    let Some(device) = device() else { return };
    let pipeline = AshLlmPipeline::load(&path, Arc::clone(&device)).expect("pipeline loads");
    assert_eq!(pipeline.device().info.name, device.info.name);
}

#[test]
fn ash_llm_prefix_cache_reuses_the_exact_prompt_prefix() {
    let dir = TempDir::new("prefix");
    let Some((pipeline, _)) = load(&dir, &Fixture::default()) else {
        return;
    };
    let pipeline = Arc::try_unwrap(pipeline)
        .expect("sole pipeline owner")
        .with_prefix_cache_budget(256 * 1024 * 1024);
    let first = pipeline.logits_topk("hello", 3, 2).expect("dump");
    assert_eq!(pipeline.prefix_cache_stats().hits, 0);
    assert_eq!(pipeline.prefix_cache_stats().misses, 1);
    let again = pipeline.logits_topk("hello", 3, 2).expect("dump");
    let stats = pipeline.prefix_cache_stats();
    assert_eq!(stats.hits, 1);
    assert_eq!(stats.reused_tokens, u64::from(first.prompt_tokens));
    assert!(stats.reused_bytes > 0);
    assert_eq!(first.steps.len(), again.steps.len());
    for (left, right) in first.steps.iter().zip(&again.steps) {
        assert_eq!(left.sampled, right.sampled);
        for ((left_id, left_logit), (right_id, right_logit)) in left.top_k.iter().zip(&right.top_k)
        {
            assert_eq!(left_id, right_id);
            assert_eq!(left_logit.to_bits(), right_logit.to_bits());
        }
    }
    pipeline.clear_prefix_cache();
    assert_eq!(pipeline.prefix_cache_stats(), PrefixCacheStats::default());
    let _ = pipeline.logits_topk("hello", 3, 2).expect("dump");
    assert_eq!(pipeline.prefix_cache_stats().misses, 1);
}

#[test]
fn ash_llm_prefix_cache_stays_off_without_a_budget() {
    let dir = TempDir::new("prefix-budget");
    let path = write_fixture(&dir, &Fixture::default());
    let Some(device) = device() else { return };
    let pipeline = AshLlmPipeline::load(&path, device)
        .expect("pipeline loads")
        .with_prefix_cache_budget(0);
    let _ = pipeline.logits_topk("hello", 3, 2).expect("dump");
    let _ = pipeline.logits_topk("hello", 3, 2).expect("dump");
    let stats = pipeline.prefix_cache_stats();
    assert_eq!(stats.hits, 0);
    assert_eq!(stats.misses, 2);
    assert_eq!(stats.reused_tokens, 0);
}

/// Measurement harness (TASK-llm-prefix-kv-reuse): cold (miss) vs warm (hit)
/// prefill on a long prompt. Run with `--ignored --nocapture`; it prints the
/// exact microseconds and asserts only the structural reuse, never a timing.
#[test]
#[ignore = "measurement harness: run with -- --ignored --nocapture"]
fn ash_llm_prefix_cache_prefill_latency_gain() {
    let dir = TempDir::new("prefix-latency");
    let Some((pipeline, _)) = load(&dir, &Fixture::default()) else {
        return;
    };
    let pipeline = Arc::try_unwrap(pipeline)
        .expect("sole pipeline owner")
        .with_prefix_cache_budget(256 * 1024 * 1024);
    // 8 x "hello " = 48 tokens, inside the fixture's 64-token context.
    let prompt = "hello ".repeat(8);
    let rounds = 8u64;
    let time_one = || {
        let started = std::time::Instant::now();
        let dump = pipeline.logits_topk(&prompt, 1, 1).expect("dump");
        (
            u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX),
            dump.prompt_tokens,
        )
    };
    let (mut cold_total, mut warm_total, mut prompt_tokens) = (0u64, 0u64, 0u32);
    for round in 0..rounds {
        pipeline.clear_prefix_cache();
        let (cold, tokens) = time_one();
        prompt_tokens = tokens;
        let (warm, _) = time_one();
        eprintln!("round {round}: cold {cold} us, warm {warm} us");
        cold_total += cold;
        warm_total += warm;
    }
    let stats = pipeline.prefix_cache_stats();
    eprintln!(
        "prefix prefill: {prompt_tokens} prompt tokens, mean cold {} us, mean warm {} us over {rounds} rounds ({} us saved, {}%)",
        cold_total / rounds,
        warm_total / rounds,
        (cold_total - warm_total) / rounds,
        100 * (cold_total - warm_total) / cold_total
    );
    // The last round ended on a hit; each `clear_prefix_cache` resets the
    // counters, so the cumulative stats cover exactly one warm request.
    assert_eq!(stats.hits, 1);
    assert_eq!(stats.reused_tokens, u64::from(prompt_tokens));
    assert!(
        warm_total < cold_total,
        "cached prefix must skip prefill work"
    );
}
