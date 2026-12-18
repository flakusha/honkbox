//! Isolated parity harness for the synthetic encoder composition.
//!
//! `rustc --edition=2024 --test ... -o /tmp/ash_encoder_parity` compiles this
//! file alone. Shims mirror the landed crate APIs so the real `encoder.rs`,
//! `decoder_ops.rs` and `embedding_pool.rs` sources are included by `#[path]`
//! with no workspace build. No Vulkan device is required: the shims stay
//! CPU-backed, and `matmul::MatMul::device()` upgrades the projection to the
//! real device pipeline when a headless device is available.

// Isolated numeric fixture: exact float/index assertions and shim APIs are intentional.
#![allow(dead_code)]
#![allow(missing_docs)]
#![allow(
    clippy::cast_precision_loss,
    clippy::collapsible_if,
    clippy::default_constructed_unit_structs,
    clippy::doc_markdown,
    clippy::erasing_op,
    clippy::float_cmp,
    clippy::identity_op,
    clippy::needless_range_loop,
    clippy::single_char_pattern,
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::unnecessary_wraps,
    clippy::useless_vec
)]

use std::path::Path;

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
}

// ---------------- real landed primitives via #[path] ----------------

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
mod encoder;

// ---------------- independent CPU reference ----------------

fn rms(values: &[f32], width: usize, gain: &[f32], eps: f32) -> Vec<f32> {
    values
        .chunks_exact(width)
        .flat_map(|row| {
            let sum: f32 = row.iter().map(|value| value * value).sum();
            let inv = (sum / width as f32 + eps).sqrt().recip();
            row.iter()
                .zip(gain)
                .map(|(&value, &scale)| value * inv * scale)
                .collect::<Vec<_>>()
        })
        .collect()
}

fn matmul(lhs: &[f32], rhs: &[f32], rows: usize, inner: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * cols];
    for row in 0..rows {
        for col in 0..cols {
            let mut sum = 0.0_f32;
            for k in 0..inner {
                sum += lhs[row * inner + k] * rhs[k * cols + col];
            }
            out[row * cols + col] = sum;
        }
    }
    out
}

/// Independent single-layer reference: no `KvPlan`, no landed primitives.
fn reference_layer(
    x: &[f32],
    valid: &[bool],
    width: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    eps: f32,
    qkv: &[f32],
    out_w: &[f32],
    pre_norm: &[f32],
    q_norm: &[f32],
    k_norm: &[f32],
) -> Vec<f32> {
    let tokens = valid.len();
    let kv_dim = kv_heads * head_dim;
    let proj_width = width + 2 * kv_dim;
    let normed = rms(x, width, pre_norm, eps);
    let projections = matmul(&normed, qkv, tokens, width, proj_width);
    let q = rms(
        &projections
            .chunks_exact(proj_width)
            .flat_map(|row| row[..width].iter().copied())
            .collect::<Vec<_>>(),
        head_dim,
        q_norm,
        eps,
    );
    let k = rms(
        &projections
            .chunks_exact(proj_width)
            .flat_map(|row| row[width..width + kv_dim].iter().copied())
            .collect::<Vec<_>>(),
        head_dim,
        k_norm,
        eps,
    );
    let v: Vec<f32> = projections
        .chunks_exact(proj_width)
        .flat_map(|row| row[width + kv_dim..].iter().copied())
        .collect();
    let group = heads / kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut attended = vec![0.0_f32; tokens * width];
    for token in 0..tokens {
        for head in 0..heads {
            let mut weights = vec![f32::NEG_INFINITY; tokens];
            for key in 0..tokens {
                if !valid[key] {
                    continue;
                }
                let q_base = token * width + head * head_dim;
                let k_base = key * kv_dim + (head / group) * head_dim;
                let dot: f32 = (0..head_dim).map(|d| q[q_base + d] * k[k_base + d]).sum();
                weights[key] = dot * scale;
            }
            let max = weights.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            for weight in &mut weights {
                *weight = (*weight - max).exp();
            }
            let total: f32 = weights.iter().sum();
            for key in 0..tokens {
                if !valid[key] {
                    continue;
                }
                let weight = weights[key] / total;
                let v_base = key * kv_dim + (head / group) * head_dim;
                for d in 0..head_dim {
                    attended[token * width + head * head_dim + d] += weight * v[v_base + d];
                }
            }
        }
    }
    let projected = matmul(&attended, out_w, tokens, width, width);
    projected
        .iter()
        .zip(x)
        .map(|(&value, &residual)| value + residual)
        .collect()
}

fn assert_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len(), "length mismatch");
    for (index, (&got, &want)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (got - want).abs() <= 1e-4,
            "element {index}: got {got}, want {want}"
        );
    }
}

fn error_message(result: Result<(), VkError>) -> String {
    match result {
        Err(VkError::Device(message)) => message,
        other => panic!("expected a Device error, got {other:?}"),
    }
}

fn tiny_geometry() -> encoder::EncoderGeometry {
    encoder::EncoderGeometry {
        width: 8,
        query_heads: 4,
        kv_heads: 2,
        head_dim: 2,
        layers: 1,
        max_tokens: 4,
        eps: 1e-5,
    }
}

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

fn tiny_weights() -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let probe = tiny_geometry();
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

#[test]
fn encoder_admitted_geometry_is_strict_and_named() {
    admitted_geometry().admitted().expect("admitted geometry");
    let mut bad = admitted_geometry();
    bad.width = 256;
    let message = error_message(bad.admitted());
    assert!(
        message.contains("width") && message.contains("512"),
        "{message}"
    );
    let mut bad = admitted_geometry();
    bad.kv_heads = 4;
    let message = error_message(bad.admitted());
    assert!(
        message.contains("kv_heads") && message.contains("2"),
        "{message}"
    );
    let message = error_message(tiny_geometry().admitted());
    assert!(
        message.contains("width") && message.contains("8"),
        "{message}"
    );
}

#[test]
fn encoder_refuses_f16_for_bf16_only_family_by_name() {
    let tensor = checkpoint::GgufTensor {
        name: "block.0.qkv".into(),
        dtype: encoder::DTYPE_F16,
        shape: vec![4, 8],
        offset: 0,
        byte_len: 64,
    };
    let requirement = encoder::TensorRequirement {
        name: "block.0.qkv",
        dtype: encoder::DTYPE_F16,
        shape: &[4, 8],
    };
    let message = error_message(encoder::admit_tensor(
        encoder::EncoderFamily::Bf16Only,
        &requirement,
        &tensor,
    ));
    assert!(message.contains("block.0.qkv"), "{message}");
    assert!(
        message.contains("F16") && message.contains("BF16-only"),
        "{message}"
    );
    encoder::admit_tensor(encoder::EncoderFamily::Flexible, &requirement, &tensor)
        .expect("flexible family admits F16");
}

#[test]
fn encoder_refuses_projector_placeholders_by_name() {
    for name in ["mmproj.vision", "text_projector.bias"] {
        let tensor = checkpoint::GgufTensor {
            name: name.into(),
            dtype: encoder::DTYPE_BF16,
            shape: vec![8],
            offset: 0,
            byte_len: 16,
        };
        let requirement = encoder::TensorRequirement {
            name,
            dtype: encoder::DTYPE_BF16,
            shape: &[8],
        };
        let message = error_message(encoder::admit_tensor(
            encoder::EncoderFamily::Flexible,
            &requirement,
            &tensor,
        ));
        assert!(
            message.contains(name) && message.contains("projector"),
            "{message}"
        );
    }
}

#[test]
fn encoder_refuses_shape_and_dtype_mismatch_by_name() {
    let tensor = checkpoint::GgufTensor {
        name: "block.0.q_norm".into(),
        dtype: encoder::DTYPE_BF16,
        shape: vec![2],
        offset: 0,
        byte_len: 4,
    };
    let wrong_name = encoder::TensorRequirement {
        name: "block.1.q_norm",
        dtype: encoder::DTYPE_BF16,
        shape: &[2],
    };
    let message = error_message(encoder::admit_tensor(
        encoder::EncoderFamily::Flexible,
        &wrong_name,
        &tensor,
    ));
    assert!(
        message.contains("block.0.q_norm") && message.contains("name mismatch"),
        "{message}"
    );

    let wrong_shape = encoder::TensorRequirement {
        name: "block.0.q_norm",
        dtype: encoder::DTYPE_BF16,
        shape: &[4],
    };
    let message = error_message(encoder::admit_tensor(
        encoder::EncoderFamily::Flexible,
        &wrong_shape,
        &tensor,
    ));
    assert!(
        message.contains("block.0.q_norm") && message.contains("shape"),
        "{message}"
    );

    let wrong_dtype = encoder::TensorRequirement {
        name: "block.0.q_norm",
        dtype: encoder::DTYPE_F32,
        shape: &[2],
    };
    let message = error_message(encoder::admit_tensor(
        encoder::EncoderFamily::Flexible,
        &wrong_dtype,
        &tensor,
    ));
    assert!(
        message.contains("block.0.q_norm") && message.contains("dtype"),
        "{message}"
    );
}

#[test]
fn encoder_admit_map_checks_metadata_and_tensor_headers() {
    let mut map = checkpoint::GgufMap::default();
    for (key, value) in [
        ("embedding_length", 512),
        ("block_count", 24),
        ("attention_head_count", 4),
        ("attention_head_count_kv", 2),
    ] {
        map.meta.insert(key.into(), value);
    }
    map.tensors.insert(
        "token_embeddings".into(),
        checkpoint::GgufTensor {
            name: "token_embeddings".into(),
            dtype: encoder::DTYPE_BF16,
            shape: vec![512, 512],
            offset: 0,
            byte_len: 512 * 512 * 2,
        },
    );
    let requirement = encoder::TensorRequirement {
        name: "token_embeddings",
        dtype: encoder::DTYPE_BF16,
        shape: &[512, 512],
    };
    encoder::admit_map(
        &map,
        &admitted_geometry(),
        encoder::EncoderFamily::Bf16Only,
        &[requirement],
    )
    .expect("admitted map");

    map.meta.insert("block_count".into(), 12);
    let message = error_message(encoder::admit_map(
        &map,
        &admitted_geometry(),
        encoder::EncoderFamily::Bf16Only,
        &[requirement],
    ));
    assert!(
        message.contains("block_count") && message.contains("24"),
        "{message}"
    );
}

#[test]
fn encoder_load_tensor_uses_gguf_reader_and_dequantizer() {
    let mut map = checkpoint::GgufMap::default();
    map.tensors.insert(
        "norm.weight".into(),
        checkpoint::GgufTensor {
            name: "norm.weight".into(),
            dtype: encoder::DTYPE_BF16,
            shape: vec![3],
            offset: 0,
            byte_len: 6,
        },
    );
    let expected = [1.0_f32, -2.0, 0.5];
    let bytes: Vec<u8> = expected
        .iter()
        .flat_map(|value| ((value.to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    map.payload.insert("norm.weight".into(), bytes);
    let decoded = encoder::load_tensor(Path::new("/unused"), &map, "norm.weight").expect("decode");
    assert_close(&decoded, &expected);
    let message = match encoder::load_tensor(Path::new("/unused"), &map, "missing.weight") {
        Err(VkError::Device(message)) => message,
        other => panic!("expected named refusal, got {other:?}"),
    };
    assert!(message.contains("missing.weight"), "{message}");
}

#[test]
fn encoder_grouped_head_expansion_matches_independent_reference() {
    let plan = llm::state::plan::KvPlan {
        name: "encoder.gqa".into(),
        query_heads: 4,
        kv_heads: 2,
        head_dim: 2,
        value_dim: 2,
        context_capacity: 2,
        sliding_window: None,
        element_bytes: 4,
    };
    assert_eq!(plan.group_size(), 2);
    assert_eq!(plan.kv_head(0), 0);
    assert_eq!(plan.kv_head(3), 1);
    let tokens = 2;
    let kv_dim = 4;
    let k: Vec<f32> = (0..tokens * kv_dim).map(|i| i as f32).collect();
    let v: Vec<f32> = (0..tokens * kv_dim).map(|i| -(i as f32)).collect();
    let (keys, values) = encoder::expand_kv(&k, &v, tokens, &plan).expect("expand");
    let group = plan.query_heads / plan.kv_heads;
    let mut expected_k = vec![0.0_f32; tokens * plan.query_heads * plan.head_dim];
    let mut expected_v = vec![0.0_f32; tokens * plan.query_heads * plan.head_dim];
    for token in 0..tokens {
        for head in 0..plan.query_heads {
            let source = token * kv_dim + (head / group) * plan.head_dim;
            let target = token * plan.query_heads * plan.head_dim + head * plan.head_dim;
            expected_k[target..target + plan.head_dim]
                .copy_from_slice(&k[source..source + plan.head_dim]);
            expected_v[target..target + plan.head_dim]
                .copy_from_slice(&v[source..source + plan.head_dim]);
        }
    }
    assert_eq!(keys, expected_k);
    assert_eq!(values, expected_v);
}

#[test]
fn encoder_mask_is_non_causal_and_excludes_padding() {
    let mask = encoder::padding_mask(&[true, false, true]).expect("mask");
    assert_eq!(mask.len(), 9);
    assert_eq!(mask[0 * 3 + 2], 0.0, "row 0 must see future key 2");
    for row in 0..3 {
        assert_eq!(mask[row * 3 + 1], f32::NEG_INFINITY);
        assert_eq!(mask[row * 3 + 0], 0.0);
        assert_eq!(mask[row * 3 + 2], 0.0);
    }
    let reference: Vec<f32> = (0..9)
        .map(|index| {
            if index % 3 == 1 {
                f32::NEG_INFINITY
            } else {
                0.0
            }
        })
        .collect();
    assert_eq!(mask, reference);
}

#[test]
fn encoder_forward_layer_matches_independent_cpu_reference() {
    let geometry = tiny_geometry();
    let tokens = 3;
    let x: Vec<f32> = (0..tokens * geometry.width)
        .map(|i| ((i * 11) % 17) as f32 / 5.0)
        .collect();
    let valid = [true, false, true];
    let (qkv, out, pre_norm, q_norm, k_norm) = tiny_weights();
    let weights = encoder::EncoderLayerWeights {
        qkv: &qkv,
        out: &out,
        pre_norm: &pre_norm,
        q_norm: &q_norm,
        k_norm: &k_norm,
    };
    let actual = encoder::forward_layer(
        &x,
        &valid,
        &geometry,
        &weights,
        &attention::Attention::default(),
    )
    .expect("forward layer");
    let expected = reference_layer(
        &x,
        &valid,
        geometry.width,
        geometry.query_heads,
        geometry.kv_heads,
        geometry.head_dim,
        geometry.eps,
        &qkv,
        &out,
        &pre_norm,
        &q_norm,
        &k_norm,
    );
    assert_close(&actual, &expected);
    assert_eq!(actual.len(), x.len());
}

#[test]
fn encoder_padding_exclusion_ignores_padded_token_values() {
    let geometry = tiny_geometry();
    let valid = [true, false, true];
    let (qkv, out, pre_norm, q_norm, k_norm) = tiny_weights();
    let weights = encoder::EncoderLayerWeights {
        qkv: &qkv,
        out: &out,
        pre_norm: &pre_norm,
        q_norm: &q_norm,
        k_norm: &k_norm,
    };
    let base: Vec<f32> = (0..valid.len() * geometry.width)
        .map(|i| ((i * 11) % 17) as f32 / 5.0)
        .collect();
    let mut changed = base.clone();
    for value in changed.iter_mut().skip(geometry.width).take(geometry.width) {
        *value = 25.0;
    }
    let attention = attention::Attention::default();
    let first = encoder::forward_layer(&base, &valid, &geometry, &weights, &attention)
        .expect("base forward");
    let second = encoder::forward_layer(&changed, &valid, &geometry, &weights, &attention)
        .expect("changed forward");
    for token in 0..valid.len() {
        if !valid[token] {
            continue;
        }
        let start = token * geometry.width;
        assert_eq!(
            first[start..start + geometry.width],
            second[start..start + geometry.width],
            "valid token {token} changed with padded values"
        );
    }
    assert_ne!(
        first[geometry.width..2 * geometry.width],
        second[geometry.width..2 * geometry.width]
    );
}

#[test]
fn encoder_pool_and_l2_match_independent_reference() {
    let rows = [0.0_f32, 0.0, 3.0, 4.0, 9.0, 12.0];
    let valid = [true, false, true];
    let mean = encoder::pool_embedding(&rows, &valid, 2, embedding_pool::PoolMode::Mean)
        .expect("mean pool");
    let sum = [rows[0] + rows[4], rows[1] + rows[5]];
    let norm = (sum[0] * sum[0] + sum[1] * sum[1]).sqrt();
    let expected = [sum[0] / norm, sum[1] / norm];
    assert_close(&mean, &expected);

    let cls =
        encoder::pool_embedding(&rows, &valid, 2, embedding_pool::PoolMode::Cls).expect("cls pool");
    // zero vector follows the landed first-basis policy
    assert_close(&cls, &[1.0, 0.0]);

    let last = encoder::pool_embedding(&rows, &valid, 2, embedding_pool::PoolMode::Last)
        .expect("last pool");
    assert_close(&last, &[0.6, 0.8]);

    let zero = encoder::pool_embedding(&[0.0; 2], &[true], 2, embedding_pool::PoolMode::Mean)
        .expect("zero pool");
    assert_eq!(zero, [1.0, 0.0]);
}

#[test]
fn encoder_forward_requires_admitted_geometry_and_layer_count() {
    let message = match encoder::forward(
        &vec![0.0; 8],
        &[true],
        &tiny_geometry(),
        &[],
        &attention::Attention::default(),
        embedding_pool::PoolMode::Mean,
    ) {
        Err(VkError::Device(message)) => message,
        other => panic!("expected named refusal, got {other:?}"),
    };
    assert!(
        message.contains("width") && message.contains("512"),
        "{message}"
    );

    let message = match encoder::forward(
        &vec![0.0; encoder::ADMITTED_WIDTH],
        &[true],
        &admitted_geometry(),
        &[],
        &attention::Attention::default(),
        embedding_pool::PoolMode::Mean,
    ) {
        Err(VkError::Device(message)) => message,
        other => panic!("expected named refusal, got {other:?}"),
    };
    assert!(
        message.contains("layer count") && message.contains("24"),
        "{message}"
    );
}

/// Absolute tolerance for the device projection: the shader accumulates f32
/// in a different order than the host reference, while the synthetic values
/// are O(1) - a wrong weight, head or index still moves an element by O(1).
const GPU_TOLERANCE: f32 = 1e-3;

fn assert_close_within(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len(), "length mismatch");
    for (index, (&got, &want)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (got - want).abs() <= tolerance,
            "element {index}: got {got}, want {want} (tolerance {tolerance})"
        );
    }
}

/// GPU twin of `encoder_forward_layer_matches_independent_cpu_reference`:
/// the QKV/output projections dispatch on the real device pipeline. Skips
/// cleanly when this host has no usable Vulkan device.
#[test]
fn encoder_forward_layer_gpu_matches_independent_cpu_reference() {
    let Some(matmul) = matmul::MatMul::device() else {
        return;
    };
    let geometry = tiny_geometry();
    let tokens = 3;
    let x: Vec<f32> = (0..tokens * geometry.width)
        .map(|i| ((i * 11) % 17) as f32 / 5.0)
        .collect();
    let valid = [true, false, true];
    let (qkv, out, pre_norm, q_norm, k_norm) = tiny_weights();
    let weights = encoder::EncoderLayerWeights {
        qkv: &qkv,
        out: &out,
        pre_norm: &pre_norm,
        q_norm: &q_norm,
        k_norm: &k_norm,
    };
    let actual = encoder::forward_layer_gpu(
        &x,
        &valid,
        &geometry,
        &weights,
        &attention::Attention::default(),
        &matmul,
    )
    .expect("gpu forward layer");
    let expected = reference_layer(
        &x,
        &valid,
        geometry.width,
        geometry.query_heads,
        geometry.kv_heads,
        geometry.head_dim,
        geometry.eps,
        &qkv,
        &out,
        &pre_norm,
        &q_norm,
        &k_norm,
    );
    assert_close_within(&actual, &expected, GPU_TOLERANCE);
    assert_eq!(actual.len(), x.len());
}
