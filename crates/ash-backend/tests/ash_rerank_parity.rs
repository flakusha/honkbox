//! Isolated parity harness for the synthetic scalar rerank head.
//!
//! `rustc --edition=2024 --test crates/ash-backend/tests/ash_rerank_parity.rs
//! -o /tmp/ash_rerank_parity` compiles this file alone. Shims mirror the
//! landed crate APIs so the real `encoder.rs` and `rerank.rs` sources are
//! included by `#[path]` with no workspace build. No Vulkan device is
//! required: the shims stay CPU-backed, and `matmul::MatMul::device()` upgrades
//! the projection to the real device pipeline when one is available. The
//! order/text assertions mirror `crates/server/src/routes/rerank.rs`
//! `scored_result` locally; no server module or DTO is imported.

// Isolated numeric fixture: exact float/index assertions and shim APIs are intentional.
#![allow(dead_code)]
#![allow(missing_docs)]
#![allow(
    clippy::cast_precision_loss,
    clippy::collapsible_if,
    clippy::default_constructed_unit_structs,
    clippy::doc_markdown,
    clippy::type_complexity,
    clippy::unnecessary_wraps
)]

// ---------------- shim: crate::VkError ----------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VkError {
    Device(String),
}

impl std::fmt::Display for VkError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Device(message) => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for VkError {}

// ---------------- shim: crate::attention (CPU run_masked) ----------------

pub mod attention {
    use crate::VkError;

    #[derive(Debug, Clone, Copy)]
    pub struct AttentionShape {
        pub seq_q: usize,
        pub seq_k: usize,
        pub head_dim: usize,
        pub value_dim: usize,
        pub heads: usize,
    }

    #[derive(Debug, Default)]
    pub struct Attention;

    impl Attention {
        /// Same contract as the landed `Attention::run_masked`: Q/V token-major,
        /// K head-blocked `[head, head_dim, seq_k]`, additive mask row-major.
        pub fn run_masked(
            &self,
            q: &[f32],
            k_t: &[f32],
            v: &[f32],
            shape: AttentionShape,
            mask: Option<&[f32]>,
        ) -> Result<Vec<f32>, VkError> {
            let bad = || VkError::Device("attention: shape mismatch".into());
            let dim = shape.head_dim.checked_mul(shape.heads).ok_or_else(bad)?;
            let value = shape.value_dim.checked_mul(shape.heads).ok_or_else(bad)?;
            let q_len = shape.seq_q.checked_mul(dim).ok_or_else(bad)?;
            let k_len = shape.seq_k.checked_mul(dim).ok_or_else(bad)?;
            let v_len = shape.seq_k.checked_mul(value).ok_or_else(bad)?;
            if shape.seq_q == 0
                || shape.seq_k == 0
                || shape.head_dim == 0
                || shape.value_dim == 0
                || shape.heads == 0
                || q.len() != q_len
                || k_t.len() != k_len
                || v.len() != v_len
            {
                return Err(bad());
            }
            if let Some(mask) = mask {
                if mask.len() != shape.seq_q * shape.seq_k {
                    return Err(VkError::Device("attention: mask length".into()));
                }
            }
            let scale = 1.0 / (shape.head_dim as f32).sqrt();
            let mut scores = vec![0.0_f32; shape.seq_k];
            let mut out = vec![0.0_f32; shape.seq_q * value];
            for head in 0..shape.heads {
                for row in 0..shape.seq_q {
                    for (column, score) in scores.iter_mut().enumerate() {
                        let mut dot = 0.0_f32;
                        for d in 0..shape.head_dim {
                            let qv = q[row * dim + head * shape.head_dim + d];
                            let kv =
                                k_t[head * shape.head_dim * shape.seq_k + d * shape.seq_k + column];
                            dot += qv * kv;
                        }
                        let bias = mask.map_or(0.0, |m| m[row * shape.seq_k + column]);
                        *score = dot * scale + bias;
                    }
                    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    if !max.is_finite() {
                        return Err(VkError::Device("attention: every key masked".into()));
                    }
                    for score in &mut scores {
                        *score = (*score - max).exp();
                    }
                    let total: f32 = scores.iter().sum();
                    if !total.is_finite() || total <= 0.0 {
                        return Err(VkError::Device("attention: softmax denominator".into()));
                    }
                    for (column, weight) in scores.iter().enumerate() {
                        let weight = *weight / total;
                        for d in 0..shape.value_dim {
                            let vv = v[column * value + head * shape.value_dim + d];
                            out[row * value + head * shape.value_dim + d] += weight * vv;
                        }
                    }
                }
            }
            Ok(out)
        }
    }
}

// ---------------- shim: crate::checkpoint ----------------

pub mod checkpoint {
    use std::collections::BTreeMap;
    use std::io;
    use std::path::Path;

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct GgufTensor {
        pub name: String,
        pub dtype: u32,
        pub shape: Vec<usize>,
        pub offset: usize,
        pub byte_len: usize,
    }

    #[derive(Debug, Clone, Default)]
    pub struct GgufMap {
        pub tensors: BTreeMap<String, GgufTensor>,
        pub meta: BTreeMap<String, u64>,
        pub payload: BTreeMap<String, Vec<u8>>,
    }

    impl GgufMap {
        pub fn get(&self, name: &str) -> Option<&GgufTensor> {
            self.tensors.get(name)
        }
        fn field(&self, key: &str) -> io::Result<Option<u64>> {
            Ok(self.meta.get(key).copied())
        }
        pub fn embedding_length(&self) -> io::Result<Option<u64>> {
            self.field("embedding_length")
        }
        pub fn block_count(&self) -> io::Result<Option<u64>> {
            self.field("block_count")
        }
        pub fn attention_head_count(&self) -> io::Result<Option<u64>> {
            self.field("attention_head_count")
        }
        pub fn attention_head_count_kv(&self) -> io::Result<Option<u64>> {
            self.field("attention_head_count_kv")
        }
        pub fn read_tensor(&self, _path: &Path, name: &str) -> io::Result<Vec<u8>> {
            self.payload
                .get(name)
                .cloned()
                .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, name.to_owned()))
        }
    }

    fn invalid(message: impl Into<String>) -> io::Error {
        io::Error::new(io::ErrorKind::InvalidData, message.into())
    }

    fn half(bits: u16) -> f32 {
        let sign = f32::from_bits(u32::from((bits >> 15) & 1) << 31);
        let exponent = (bits >> 10) & 0x1f;
        let mantissa = bits & 0x3ff;
        if exponent == 0 {
            sign * (f32::from(mantissa) / 1024.0) * 2.0_f32.powi(-14)
        } else if exponent == 31 {
            if mantissa == 0 {
                sign * f32::INFINITY
            } else {
                f32::NAN
            }
        } else {
            sign * (1.0 + f32::from(mantissa) / 1024.0) * 2.0_f32.powi(i32::from(exponent) - 15)
        }
    }

    /// Mirrors the landed decoder for the F32/F16/BF16 types used here.
    pub fn decode_gguf_tensor(bytes: &[u8], tensor: &GgufTensor) -> io::Result<Vec<f32>> {
        let elements: usize = tensor.shape.iter().product();
        let width = match tensor.dtype {
            0 => 4,
            1 | 30 => 2,
            other => return Err(invalid(format!("unsupported dtype {other}"))),
        };
        if bytes.len() != elements * width {
            return Err(invalid("payload byte length mismatch"));
        }
        Ok(bytes
            .chunks_exact(width)
            .map(|chunk| match tensor.dtype {
                0 => f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
                1 => half(u16::from_le_bytes([chunk[0], chunk[1]])),
                _ => f32::from_bits(u32::from(u16::from_le_bytes([chunk[0], chunk[1]])) << 16),
            })
            .collect())
    }
}

// ---------------- shim: crate::dit::block::matmul_rows ----------------

pub mod dit {
    pub mod block {
        use crate::VkError;

        pub(crate) fn matmul_rows(
            lhs: &[f32],
            rhs: &[f32],
            out: &mut [f32],
            rows: usize,
            inner: usize,
            cols: usize,
        ) -> Result<(), VkError> {
            let bad = || VkError::Device("matmul_rows: length mismatch".into());
            if lhs.len() != rows * inner || rhs.len() != inner * cols || out.len() != rows * cols {
                return Err(bad());
            }
            for row in 0..rows {
                for col in 0..cols {
                    let mut sum = 0.0_f32;
                    for k in 0..inner {
                        sum += lhs[row * inner + k] * rhs[k * cols + col];
                    }
                    out[row * cols + col] = sum;
                }
            }
            Ok(())
        }
    }
}

// ---------------- shim: crate::matmul::MatMul ----------------

pub mod matmul {
    use crate::VkError;

    /// CPU oracle by default; the real device-bound pipeline when this host
    /// has a usable headless Vulkan device (see [`MatMul::device`]).
    pub enum MatMul {
        Cpu,
        #[cfg(feature = "ash-compute")]
        Device(Box<honkbox_ash_backend::matmul::MatMul>),
    }

    impl MatMul {
        /// CPU-backed stand-in: no GPU dispatch, exact host arithmetic.
        pub const fn cpu() -> Self {
            Self::Cpu
        }

        /// Real device-bound pipeline, or `None` when no Vulkan environment is
        /// usable; callers then keep the CPU shim path and skip cleanly.
        pub fn device() -> Option<Self> {
            #[cfg(feature = "ash-compute")]
            {
                use std::sync::Arc;

                let device = match honkbox_ash_backend::device::VulkanDevice::headless() {
                    Ok(device) => Arc::new(device),
                    Err(error) => {
                        eprintln!("skipping device matmul: no usable Vulkan environment ({error})");
                        return None;
                    }
                };
                match honkbox_ash_backend::matmul::MatMul::new(device) {
                    Ok(matmul) => return Some(Self::Device(Box::new(matmul))),
                    Err(error) => eprintln!("skipping device matmul: {error}"),
                }
            }
            None
        }

        pub fn run(
            &self,
            lhs: &[f32],
            rhs: &[f32],
            rows: usize,
            inner: usize,
            cols: usize,
        ) -> Result<Vec<f32>, VkError> {
            match self {
                Self::Cpu => {
                    let mut out = vec![0.0; rows * cols];
                    crate::dit::block::matmul_rows(lhs, rhs, &mut out, rows, inner, cols)?;
                    Ok(out)
                }
                #[cfg(feature = "ash-compute")]
                Self::Device(matmul) => matmul
                    .run(lhs, rhs, rows, inner, cols)
                    .map_err(|error| VkError::Device(error.to_string())),
            }
        }
    }
}

// ---------------- shim: crate::llm::state::plan::KvPlan ----------------

pub mod llm {
    pub mod state {
        pub mod plan {
            #[derive(Debug, Clone, PartialEq, Eq)]
            pub struct KvPlan {
                pub name: String,
                pub query_heads: usize,
                pub kv_heads: usize,
                pub head_dim: usize,
                pub value_dim: usize,
                pub context_capacity: usize,
                pub sliding_window: Option<usize>,
                pub element_bytes: usize,
            }

            impl KvPlan {
                pub fn group_size(&self) -> usize {
                    self.query_heads / self.kv_heads
                }
                pub fn kv_head(&self, query_head: usize) -> usize {
                    query_head / self.group_size()
                }
            }
        }
    }

    // The real modules use `crate::llm::encoder::*`; expose them here too.
    pub use crate::encoder;
    pub use crate::rerank;
}

// ---------------- real landed sources via #[path] ----------------

#[path = "../src/embedding_pool.rs"]
pub mod embedding_pool;

#[path = "../src/decoder_ops.rs"]
pub mod decoder_ops;

pub mod model {
    pub mod decoder_ops {
        pub use crate::decoder_ops::{qk_norm, rms_norm};
    }
}

#[path = "../src/llm/encoder.rs"]
pub mod encoder;

#[path = "../src/llm/rerank.rs"]
pub mod rerank;

// ---------------- independent CPU f64 reference ----------------

fn reference_score(vector: &[f32], head: &[f32], bias: f32) -> f64 {
    f64::from(bias)
        + vector
            .iter()
            .zip(head)
            .map(|(&value, &weight)| f64::from(value) * f64::from(weight))
            .sum::<f64>()
}

/// Local mirror of server `scored_result` (the model name is not needed for
/// the ordering contract): stable score-descending order, index tie-break,
/// `top_n` cut and optional original text.
#[derive(Debug, Clone, PartialEq)]
struct WireItem {
    index: usize,
    score: f64,
    text: Option<String>,
}

fn scored_result(
    texts: &[String],
    scores: Vec<f64>,
    top_n: Option<usize>,
    return_text: bool,
) -> Vec<WireItem> {
    let mut results: Vec<WireItem> = scores
        .into_iter()
        .enumerate()
        .map(|(index, score)| WireItem {
            index,
            score,
            text: return_text.then(|| texts[index].clone()),
        })
        .collect();
    results.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.index.cmp(&b.index))
    });
    results.truncate(top_n.unwrap_or(results.len()).min(results.len()));
    results
}

fn assert_matches_wire(ranked: &[rerank::RankedCandidate], wire: &[WireItem]) {
    assert_eq!(ranked.len(), wire.len(), "result length");
    for (got, want) in ranked.iter().zip(wire) {
        assert_eq!(got.index, want.index, "stable order");
        assert!(
            (f64::from(got.score) - want.score).abs() <= 1e-3,
            "candidate {}: got {}, want {}",
            got.index,
            got.score,
            want.score
        );
    }
}

fn error_message(result: Result<Vec<rerank::RankedCandidate>, VkError>) -> String {
    match result {
        Err(VkError::Device(message)) => message,
        other => panic!("expected a Device error, got {other:?}"),
    }
}

fn head_weights() -> Vec<f32> {
    (0..encoder::ADMITTED_WIDTH)
        .map(|index| ((index % 17) as f32 - 8.0) / 16.0)
        .collect()
}

fn vector(seed: usize) -> Vec<f32> {
    (0..encoder::ADMITTED_WIDTH)
        .map(|index| ((index + seed * 13) % 29) as f32 / 14.0 - 1.0)
        .collect()
}

#[test]
fn rerank_matches_independent_f64_reference_and_scored_result_order() {
    let weights = head_weights();
    let vectors: Vec<Vec<f32>> = (0..4).map(vector).collect();
    let candidates: Vec<Option<&[f32]>> = vectors
        .iter()
        .map(|vector| Some(vector.as_slice()))
        .collect();
    let texts = vec![
        "alpha".to_owned(),
        "beta".to_owned(),
        "gamma".to_owned(),
        "delta".to_owned(),
    ];
    let bias = 0.125;

    let ranked = rerank::rank(&candidates, &weights, bias, encoder::DTYPE_F32, Some(3))
        .expect("admitted rerank");
    let reference: Vec<f64> = vectors
        .iter()
        .map(|vector| reference_score(vector, &weights, bias))
        .collect();
    let wire = scored_result(&texts, reference.clone(), Some(3), true);

    assert_matches_wire(&ranked, &wire);
    for item in &ranked {
        let want = reference[item.index];
        assert!(
            (f64::from(item.score) - want).abs() <= 1e-3,
            "f64 reference for candidate {}: got {}, want {}",
            item.index,
            item.score,
            want
        );
    }
    assert_eq!(wire[0].text.as_deref(), Some(texts[wire[0].index].as_str()));
}

#[test]
fn rerank_ties_keep_original_index_order() {
    let weights = head_weights();
    let pooled = vector(7);
    let candidates = vec![
        Some(pooled.as_slice()),
        Some(pooled.as_slice()),
        Some(pooled.as_slice()),
    ];
    let ranked = rerank::rank(&candidates, &weights, 0.0, encoder::DTYPE_F32, None)
        .expect("admitted rerank");
    let indices: Vec<usize> = ranked.iter().map(|item| item.index).collect();
    assert_eq!(indices, vec![0, 1, 2]);
    let reference = reference_score(&pooled, &weights, 0.0);
    let wire = scored_result(&[], vec![reference; 3], None, false);
    assert_matches_wire(&ranked, &wire);
}

#[test]
fn rerank_refuses_wrong_dimension_by_name() {
    let weights = head_weights();
    let pooled = vector(1);
    let short_head = &weights[..encoder::ADMITTED_WIDTH - 1];
    let message = error_message(rerank::rank(
        &[Some(pooled.as_slice())],
        short_head,
        0.0,
        encoder::DTYPE_F32,
        None,
    ));
    assert!(message.contains("head dimension"), "{message}");

    let short_vector = &pooled[..encoder::ADMITTED_WIDTH - 1];
    let message = error_message(rerank::rank(
        &[Some(pooled.as_slice()), Some(short_vector)],
        &weights,
        0.0,
        encoder::DTYPE_F32,
        None,
    ));
    assert!(message.contains("candidate 1 dimension"), "{message}");
}

#[test]
fn rerank_refuses_non_f32_dtype_by_name() {
    let weights = head_weights();
    let pooled = vector(2);
    for dtype in [encoder::DTYPE_F16, encoder::DTYPE_BF16] {
        let message = error_message(rerank::rank(
            &[Some(pooled.as_slice())],
            &weights,
            0.0,
            dtype,
            None,
        ));
        assert!(
            message.contains(&format!("dtype {dtype} not admitted")),
            "{message}"
        );
    }
}

#[test]
fn rerank_refuses_non_finite_values_by_name() {
    let weights = head_weights();
    let mut pooled = vector(3);
    pooled[11] = f32::NAN;
    let message = error_message(rerank::rank(
        &[Some(pooled.as_slice())],
        &weights,
        0.0,
        encoder::DTYPE_F32,
        None,
    ));
    assert!(
        message.contains("candidate 0 vector[11] is not finite"),
        "{message}"
    );

    let mut bad_head = weights.clone();
    bad_head[2] = f32::INFINITY;
    let message = error_message(rerank::rank(
        &[Some(vector(0).as_slice())],
        &bad_head,
        0.0,
        encoder::DTYPE_F32,
        None,
    ));
    assert!(message.contains("head[2] is not finite"), "{message}");

    let message = error_message(rerank::rank(
        &[Some(vector(0).as_slice())],
        &weights,
        f32::NAN,
        encoder::DTYPE_F32,
        None,
    ));
    assert!(message.contains("bias must be finite"), "{message}");
}

#[test]
fn rerank_refuses_missing_vector_by_name() {
    let weights = head_weights();
    let pooled = vector(4);
    let candidates = vec![Some(pooled.as_slice()), None];
    let message = error_message(rerank::rank(
        &candidates,
        &weights,
        0.0,
        encoder::DTYPE_F32,
        None,
    ));
    assert!(
        message.contains("candidate 1 has no pooled vector"),
        "{message}"
    );
}

#[test]
fn rerank_top_n_boundaries_match_wire() {
    let weights = head_weights();
    let vectors: Vec<Vec<f32>> = (0..3).map(vector).collect();
    let candidates: Vec<Option<&[f32]>> = vectors
        .iter()
        .map(|vector| Some(vector.as_slice()))
        .collect();
    let reference: Vec<f64> = vectors
        .iter()
        .map(|vector| reference_score(vector, &weights, 0.0))
        .collect();
    for top_n in [None, Some(0), Some(1), Some(9)] {
        let ranked =
            rerank::rank(&candidates, &weights, 0.0, encoder::DTYPE_F32, top_n).expect("top_n");
        let wire = scored_result(&[], reference.clone(), top_n, false);
        assert_matches_wire(&ranked, &wire);
    }
}

#[test]
fn rerank_scores_a1_pooled_vector_without_request_state() {
    let dim = encoder::ADMITTED_WIDTH;
    let rows: Vec<f32> = (0..3 * dim)
        .map(|index| ((index % 11) as f32) / 11.0)
        .collect();
    let valid = [true, false, true];
    let pooled = encoder::pool_embedding(&rows, &valid, dim, embedding_pool::PoolMode::Mean)
        .expect("A1 pooled vector");
    assert_eq!(pooled.len(), dim);

    let weights = head_weights();
    let candidates = [Some(pooled.as_slice())];
    let first =
        rerank::rank(&candidates, &weights, 0.0, encoder::DTYPE_F32, None).expect("first request");
    let repeated = rerank::rank(&candidates, &weights, 0.0, encoder::DTYPE_F32, None)
        .expect("repeated request");
    assert_eq!(first, repeated);

    let other_pooled = encoder::pool_embedding(&rows, &valid, dim, embedding_pool::PoolMode::Cls)
        .expect("second A1 pooled vector");
    let second = rerank::rank(
        &[Some(other_pooled.as_slice())],
        &weights,
        0.0,
        encoder::DTYPE_F32,
        None,
    )
    .expect("second request");
    let wire = scored_result(
        &[],
        vec![reference_score(&other_pooled, &weights, 0.0)],
        None,
        false,
    );
    assert_matches_wire(&second, &wire);
}

/// Admitted A1 geometry so the pooled vector stays rankable by `rerank::rank`.
fn admitted_geometry() -> encoder::EncoderGeometry {
    encoder::EncoderGeometry {
        width: encoder::ADMITTED_WIDTH,
        query_heads: encoder::ADMITTED_QUERY_HEADS,
        kv_heads: encoder::ADMITTED_KV_HEADS,
        head_dim: encoder::ADMITTED_WIDTH / encoder::ADMITTED_QUERY_HEADS,
        layers: encoder::ADMITTED_LAYERS,
        max_tokens: 512,
        eps: 1e-5,
    }
}

fn weight(value: usize) -> f32 {
    ((value % 23) as f32) / 7.0 - 1.0
}

fn encoder_weights() -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let probe = admitted_geometry();
    let kv_dim = probe.kv_heads * probe.head_dim;
    let qkv_len = probe.width * (probe.width + 2 * kv_dim);
    let out_len = probe.width * probe.width;
    (
        (0..qkv_len).map(weight).collect(),
        (0..out_len).map(|i| weight(i + 37)).collect(),
        (0..probe.width)
            .map(|i| 1.0 + weight(i + 11) * 0.1)
            .collect(),
        (0..probe.head_dim)
            .map(|i| 1.0 + weight(i + 3) * 0.1)
            .collect(),
        (0..probe.head_dim)
            .map(|i| 1.0 + weight(i + 5) * 0.1)
            .collect(),
    )
}

/// Same layer on host and device, then the same rerank head over both pooled
/// vectors: the device projection must not change the ranking or the score
/// beyond f32 accumulation-order noise. Skips cleanly without Vulkan.
#[test]
fn rerank_scores_gpu_encoded_pooled_vector_like_cpu() {
    let Some(matmul) = matmul::MatMul::device() else {
        return;
    };
    let geometry = admitted_geometry();
    let tokens = 3;
    let x: Vec<f32> = (0..tokens * geometry.width)
        .map(|i| ((i * 11) % 17) as f32 / 5.0)
        .collect();
    let valid = [true, false, true];
    let (qkv, out, pre_norm, q_norm, k_norm) = encoder_weights();
    let weights = encoder::EncoderLayerWeights {
        qkv: &qkv,
        out: &out,
        pre_norm: &pre_norm,
        q_norm: &q_norm,
        k_norm: &k_norm,
    };
    let cpu = encoder::forward_layer(
        &x,
        &valid,
        &geometry,
        &weights,
        &attention::Attention::default(),
    )
    .expect("cpu forward layer");
    let gpu = encoder::forward_layer_gpu(
        &x,
        &valid,
        &geometry,
        &weights,
        &attention::Attention::default(),
        &matmul,
    )
    .expect("gpu forward layer");
    let pooled = |hidden: &[f32]| {
        encoder::pool_embedding(
            hidden,
            &valid,
            geometry.width,
            embedding_pool::PoolMode::Mean,
        )
        .expect("A1 pooled vector")
    };
    let head = head_weights();
    let ranked = |vector: &[f32]| {
        rerank::rank(&[Some(vector)], &head, 0.0, encoder::DTYPE_F32, None).expect("rerank request")
    };
    let cpu_ranked = ranked(&pooled(&cpu));
    let gpu_ranked = ranked(&pooled(&gpu));
    assert_eq!(cpu_ranked.len(), 1);
    assert_eq!(gpu_ranked.len(), 1);
    assert_eq!(cpu_ranked[0].index, gpu_ranked[0].index);
    assert!(
        (cpu_ranked[0].score - gpu_ranked[0].score).abs() <= 1e-3,
        "score drift: cpu {}, gpu {}",
        cpu_ranked[0].score,
        gpu_ranked[0].score
    );
}
