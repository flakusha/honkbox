//! Synthetic encoder-only GGUF forward composed from landed Ash primitives.
//!
//! ponytail: host-f32 reference. Caller supplies token rows, weights and one
//! `Attention`. No second GGUF reader, attention kernel or pooling code, no
//! device/sampler/route/cache/DTO state.

use crate::VkError;
use crate::attention::{Attention, AttentionShape};
use crate::checkpoint::{GgufMap, GgufTensor, decode_gguf_tensor};
use crate::dit::block::matmul_rows;
use crate::embedding_pool::{PoolMode, l2_normalize, pool_rows};
use crate::llm::state::plan::KvPlan;
use crate::matmul::MatMul;
use crate::model::decoder_ops::{qk_norm, rms_norm};
use std::io;
use std::path::Path;

/// The only geometry this synthetic reference admits.
pub const ADMITTED_WIDTH: usize = 512;
/// Query head count admitted by the synthetic geometry.
pub const ADMITTED_QUERY_HEADS: usize = 4;
/// Shared key/value head count admitted by the synthetic geometry.
pub const ADMITTED_KV_HEADS: usize = 2;
/// Layer count admitted by the synthetic geometry.
pub const ADMITTED_LAYERS: usize = 24;

// ggml type IDs used by admitted encoder weights.
/// FP32 type ID.
pub const DTYPE_F32: u32 = 0;
/// FP16 type ID.
pub const DTYPE_F16: u32 = 1;
/// BF16 type ID.
pub const DTYPE_BF16: u32 = 30;

fn invalid(message: impl Into<String>) -> VkError {
    VkError::Device(message.into())
}

fn area(a: usize, b: usize, field: &str) -> Result<usize, VkError> {
    a.checked_mul(b)
        .ok_or_else(|| invalid(format!("encoder: '{field}' element count overflow")))
}

fn require_len(actual: usize, expected: usize, field: &str) -> Result<(), VkError> {
    if actual == expected {
        Ok(())
    } else {
        Err(invalid(format!(
            "encoder: '{field}' length {actual} must be {expected}"
        )))
    }
}

/// Structural geometry of one synthetic encoder stack.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EncoderGeometry {
    /// Hidden width; equals `query_heads * head_dim`.
    pub width: usize,
    /// Query head count.
    pub query_heads: usize,
    /// Shared key/value head count.
    pub kv_heads: usize,
    /// Width of one attention head.
    pub head_dim: usize,
    /// Stack depth.
    pub layers: usize,
    /// Largest admitted token count.
    pub max_tokens: usize,
    /// Norm epsilon shared by `RMSNorm` and `QKNorm`.
    pub eps: f32,
}

impl EncoderGeometry {
    /// Reject structurally impossible geometry before any buffer allocation.
    pub fn validate(&self) -> Result<(), VkError> {
        if self.width == 0
            || self.query_heads == 0
            || self.kv_heads == 0
            || self.head_dim == 0
            || self.layers == 0
            || self.max_tokens == 0
            || !self.eps.is_finite()
            || self.eps <= 0.0
        {
            return Err(invalid(
                "encoder geometry: widths, layers and eps must be valid",
            ));
        }
        if !self.query_heads.is_multiple_of(self.kv_heads) {
            return Err(invalid(
                "encoder geometry: kv_heads must divide query_heads",
            ));
        }
        require_len(
            area(self.query_heads, self.head_dim, "geometry")?,
            self.width,
            "width",
        )?;
        Ok(())
    }

    /// Require the one small geometry this reference supports.
    pub fn admitted(&self) -> Result<(), VkError> {
        self.validate()?;
        for (field, actual, expected) in [
            ("width", self.width, ADMITTED_WIDTH),
            ("query_heads", self.query_heads, ADMITTED_QUERY_HEADS),
            ("kv_heads", self.kv_heads, ADMITTED_KV_HEADS),
            ("layers", self.layers, ADMITTED_LAYERS),
        ] {
            if actual != expected {
                return Err(invalid(format!(
                    "encoder geometry: {field} {actual} not admitted, expected {expected}"
                )));
            }
        }
        Ok(())
    }
}

/// Weight-family contract: BF16-only families must never consume F16 tensors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncoderFamily {
    /// Published weights are BF16 or F32 only.
    Bf16Only,
    /// BF16, F32 and F16 are published.
    Flexible,
}

/// One required tensor: exact name, ggml dtype and file-order shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorRequirement<'a> {
    /// Tensor name from the GGUF tensor-info table.
    pub name: &'a str,
    /// Required ggml dtype ID.
    pub dtype: u32,
    /// Required dimensions in file (`ne`) order.
    pub shape: &'a [usize],
}

fn expect_metadata(
    value: io::Result<Option<u64>>,
    field: &str,
    expected: usize,
) -> Result<(), VkError> {
    let actual =
        value.map_err(|error| invalid(format!("encoder: metadata '{field}' invalid: {error}")))?;
    match actual {
        Some(found) if found == expected as u64 => Ok(()),
        Some(found) => Err(invalid(format!(
            "encoder: metadata '{field}' {found} mismatch, expected {expected}"
        ))),
        None => Err(invalid(format!("encoder: metadata '{field}' missing"))),
    }
}

/// Validate one tensor header by name; every refusal names the tensor.
pub fn admit_tensor(
    family: EncoderFamily,
    requirement: &TensorRequirement<'_>,
    tensor: &GgufTensor,
) -> Result<(), VkError> {
    let name = &tensor.name;
    if name.contains("mmproj") || name.contains("projector") {
        return Err(invalid(format!(
            "encoder: tensor '{name}' is a projector placeholder, not an encoder weight"
        )));
    }
    if name != requirement.name {
        return Err(invalid(format!(
            "encoder: tensor '{name}' name mismatch, expected '{}'",
            requirement.name
        )));
    }
    if tensor.dtype == DTYPE_F16 && family == EncoderFamily::Bf16Only {
        return Err(invalid(format!(
            "encoder: tensor '{name}' dtype F16 is not admitted for a BF16-only family"
        )));
    }
    let dtype_ok = tensor.dtype == DTYPE_F32
        || tensor.dtype == DTYPE_BF16
        || (family == EncoderFamily::Flexible && tensor.dtype == DTYPE_F16);
    if !dtype_ok {
        return Err(invalid(format!(
            "encoder: tensor '{name}' dtype {} is not admitted",
            tensor.dtype
        )));
    }
    if tensor.dtype != requirement.dtype {
        return Err(invalid(format!(
            "encoder: tensor '{name}' dtype {} mismatch, expected {}",
            tensor.dtype, requirement.dtype
        )));
    }
    if tensor.shape != requirement.shape {
        return Err(invalid(format!(
            "encoder: tensor '{name}' shape {:?} mismatch, expected {:?}",
            tensor.shape, requirement.shape
        )));
    }
    Ok(())
}

/// Validate GGUF metadata and every required tensor header before payload reads.
pub fn admit_map(
    map: &GgufMap,
    geometry: &EncoderGeometry,
    family: EncoderFamily,
    requirements: &[TensorRequirement<'_>],
) -> Result<(), VkError> {
    geometry.admitted()?;
    expect_metadata(map.embedding_length(), "embedding_length", ADMITTED_WIDTH)?;
    expect_metadata(map.block_count(), "block_count", ADMITTED_LAYERS)?;
    expect_metadata(
        map.attention_head_count(),
        "attention_head_count",
        ADMITTED_QUERY_HEADS,
    )?;
    expect_metadata(
        map.attention_head_count_kv(),
        "attention_head_count_kv",
        ADMITTED_KV_HEADS,
    )?;
    for requirement in requirements {
        let tensor = map.get(requirement.name).ok_or_else(|| {
            invalid(format!(
                "encoder: tensor '{}' missing from checkpoint",
                requirement.name
            ))
        })?;
        admit_tensor(family, requirement, tensor)?;
    }
    Ok(())
}

/// Decode one admitted tensor with the landed GGUF reader and dequantizer.
pub fn load_tensor(path: &Path, map: &GgufMap, name: &str) -> Result<Vec<f32>, VkError> {
    let tensor = map
        .get(name)
        .ok_or_else(|| invalid(format!("encoder: tensor '{name}' missing from checkpoint")))?;
    let bytes = map
        .read_tensor(path, name)
        .map_err(|error| invalid(format!("encoder: tensor '{name}' read failed: {error}")))?;
    decode_gguf_tensor(&bytes, tensor)
        .map_err(|error| invalid(format!("encoder: tensor '{name}' decode failed: {error}")))
}

/// Additive non-causal mask: valid keys stay visible to every query row.
pub fn padding_mask(valid: &[bool]) -> Result<Vec<f32>, VkError> {
    let tokens = valid.len();
    let mut mask = vec![0.0; area(tokens, tokens, "mask")?];
    for (column, &is_valid) in valid.iter().enumerate() {
        if !is_valid {
            for row in 0..tokens {
                mask[row * tokens + column] = f32::NEG_INFINITY;
            }
        }
    }
    Ok(mask)
}

/// Expand K/V from unique KV heads to query heads via the landed `KvPlan`.
pub fn expand_kv(
    k: &[f32],
    v: &[f32],
    tokens: usize,
    plan: &KvPlan,
) -> Result<(Vec<f32>, Vec<f32>), VkError> {
    if plan.group_size() == 0 || plan.query_heads != plan.group_size() * plan.kv_heads {
        return Err(invalid(
            "encoder.gqa: query_heads must equal kv_heads * group_size",
        ));
    }
    let kv_dim = area(plan.kv_heads, plan.head_dim, "kv_dim")?;
    let query_dim = area(plan.query_heads, plan.head_dim, "query_dim")?;
    require_len(k.len(), area(tokens, kv_dim, "key")?, "key")?;
    require_len(v.len(), area(tokens, kv_dim, "value")?, "value")?;
    let mut keys = vec![0.0; area(tokens, query_dim, "expanded key")?];
    let mut values = vec![0.0; area(tokens, query_dim, "expanded value")?];
    for token in 0..tokens {
        for query_head in 0..plan.query_heads {
            let source = token * kv_dim + plan.kv_head(query_head) * plan.head_dim;
            let target = token * query_dim + query_head * plan.head_dim;
            keys[target..target + plan.head_dim]
                .copy_from_slice(&k[source..source + plan.head_dim]);
            values[target..target + plan.head_dim]
                .copy_from_slice(&v[source..source + plan.head_dim]);
        }
    }
    Ok((keys, values))
}

/// Reblock token-major `[token, head, dim]` K into `[head, dim, token]`.
fn transpose_k(k: &[f32], tokens: usize, heads: usize, head_dim: usize) -> Vec<f32> {
    let mut out = vec![0.0; k.len()];
    for token in 0..tokens {
        for head in 0..heads {
            for dim in 0..head_dim {
                let source = token * heads * head_dim + head * head_dim + dim;
                let target = head * head_dim * tokens + dim * tokens + token;
                out[target] = k[source];
            }
        }
    }
    out
}

/// One layer's caller-owned, row-major projections and norms.
#[derive(Debug, Clone, Copy)]
pub struct EncoderLayerWeights<'a> {
    /// `[width, width + 2 * kv_dim]` QKV projection.
    pub qkv: &'a [f32],
    /// `[width, width]` output projection.
    pub out: &'a [f32],
    /// `[width]` pre-attention `RMSNorm` gain.
    pub pre_norm: &'a [f32],
    /// `[head_dim]` query `QKNorm` gain.
    pub q_norm: &'a [f32],
    /// `[head_dim]` key `QKNorm` gain.
    pub k_norm: &'a [f32],
}

fn validate_weights(
    geometry: &EncoderGeometry,
    weights: &EncoderLayerWeights<'_>,
) -> Result<(), VkError> {
    let kv_dim = area(geometry.kv_heads, geometry.head_dim, "kv_dim")?;
    let proj_width = geometry
        .width
        .checked_add(area(2, kv_dim, "qkv tail")?)
        .ok_or_else(|| invalid("encoder: qkv width overflow"))?;
    for (field, got, expected) in [
        (
            "qkv",
            weights.qkv.len(),
            area(geometry.width, proj_width, "qkv")?,
        ),
        (
            "out",
            weights.out.len(),
            area(geometry.width, geometry.width, "out")?,
        ),
        ("pre_norm", weights.pre_norm.len(), geometry.width),
        ("q_norm", weights.q_norm.len(), geometry.head_dim),
        ("k_norm", weights.k_norm.len(), geometry.head_dim),
    ] {
        require_len(got, expected, field)?;
    }
    for (field, values) in [
        ("qkv", weights.qkv),
        ("out", weights.out),
        ("pre_norm", weights.pre_norm),
        ("q_norm", weights.q_norm),
        ("k_norm", weights.k_norm),
    ] {
        if !values.iter().all(|value| value.is_finite()) {
            return Err(invalid(format!("encoder weight '{field}' must be finite")));
        }
    }
    Ok(())
}

/// Run one non-causal, grouped-query encoder layer over caller-owned weights.
pub fn forward_layer(
    x: &[f32],
    valid: &[bool],
    geometry: &EncoderGeometry,
    weights: &EncoderLayerWeights<'_>,
    attention: &Attention,
) -> Result<Vec<f32>, VkError> {
    forward_layer_on(x, valid, geometry, weights, attention, None)
}

/// GPU twin of [`forward_layer`]: the QKV and output projections dispatch on
/// the caller's device-bound [`MatMul`]; grouped-query attention, norms and the
/// residual add stay on the host. GPU errors propagate — no CPU fallback.
///
/// # Errors
///
/// The same [`VkError`]s as [`forward_layer`], plus any dispatch or
/// device-admission failure from [`MatMul::run`].
pub fn forward_layer_gpu(
    x: &[f32],
    valid: &[bool],
    geometry: &EncoderGeometry,
    weights: &EncoderLayerWeights<'_>,
    attention: &Attention,
    matmul: &MatMul,
) -> Result<Vec<f32>, VkError> {
    forward_layer_on(x, valid, geometry, weights, attention, Some(matmul))
}

fn forward_layer_on(
    x: &[f32],
    valid: &[bool],
    geometry: &EncoderGeometry,
    weights: &EncoderLayerWeights<'_>,
    attention: &Attention,
    matmul: Option<&MatMul>,
) -> Result<Vec<f32>, VkError> {
    geometry.validate()?;
    let tokens = valid.len();
    if tokens == 0 || tokens > geometry.max_tokens {
        return Err(invalid("encoder: token count outside 1..=max_tokens"));
    }
    if !valid.iter().any(|&flag| flag) {
        return Err(invalid("encoder: no valid tokens"));
    }
    let width = geometry.width;
    let heads = geometry.query_heads;
    let head_dim = geometry.head_dim;
    let kv_dim = area(geometry.kv_heads, head_dim, "kv_dim")?;
    let proj_width = width
        .checked_add(area(2, kv_dim, "qkv tail")?)
        .ok_or_else(|| invalid("encoder: qkv width overflow"))?;
    require_len(x.len(), area(tokens, width, "x")?, "x")?;
    validate_weights(geometry, weights)?;

    let mut normed = vec![0.0; x.len()];
    rms_norm(
        x,
        &mut normed,
        tokens,
        width,
        weights.pre_norm,
        geometry.eps,
    )?;
    let projections = project(&normed, weights.qkv, tokens, width, proj_width, matmul)?;

    let mut q = vec![0.0; area(tokens, width, "q")?];
    let mut k = vec![0.0; area(tokens, kv_dim, "k")?];
    let mut v = vec![0.0; area(tokens, kv_dim, "v")?];
    for token in 0..tokens {
        let row = token * proj_width;
        let q_row = token * width;
        let kv_row = token * kv_dim;
        q[q_row..q_row + width].copy_from_slice(&projections[row..row + width]);
        k[kv_row..kv_row + kv_dim].copy_from_slice(&projections[row + width..row + width + kv_dim]);
        v[kv_row..kv_row + kv_dim]
            .copy_from_slice(&projections[row + width + kv_dim..row + proj_width]);
    }

    let mut qn = vec![0.0; q.len()];
    let mut kn = vec![0.0; k.len()];
    qk_norm(
        &q,
        &mut qn,
        tokens,
        heads,
        head_dim,
        weights.q_norm,
        geometry.eps,
    )?;
    qk_norm(
        &k,
        &mut kn,
        tokens,
        geometry.kv_heads,
        head_dim,
        weights.k_norm,
        geometry.eps,
    )?;

    let plan = KvPlan {
        name: "encoder.gqa".into(),
        query_heads: heads,
        kv_heads: geometry.kv_heads,
        head_dim,
        value_dim: head_dim,
        context_capacity: tokens,
        sliding_window: None,
        element_bytes: 4,
    };
    let (keys, values) = expand_kv(&kn, &v, tokens, &plan)?;
    let attended = attention.run_masked(
        &qn,
        &transpose_k(&keys, tokens, heads, head_dim),
        &values,
        AttentionShape {
            seq_q: tokens,
            seq_k: tokens,
            head_dim,
            value_dim: head_dim,
            heads,
        },
        Some(&padding_mask(valid)?),
    )?;

    let mut out = project(&attended, weights.out, tokens, width, width, matmul)?;
    for (value, &residual) in out.iter_mut().zip(x) {
        *value += residual;
    }
    Ok(out)
}

/// One dense `[rows, inner] × [inner, cols]` projection: the CPU oracle or
/// the caller's device-bound [`MatMul`].
fn project(
    lhs: &[f32],
    rhs: &[f32],
    rows: usize,
    inner: usize,
    cols: usize,
    matmul: Option<&MatMul>,
) -> Result<Vec<f32>, VkError> {
    if let Some(matmul) = matmul {
        require_len(lhs.len(), area(rows, inner, "lhs")?, "lhs")?;
        require_len(rhs.len(), area(inner, cols, "rhs")?, "rhs")?;
        if !lhs.iter().chain(rhs).all(|value| value.is_finite()) {
            return Err(invalid("encoder projection inputs must be finite"));
        }
        matmul.run(lhs, rhs, rows, inner, cols)
    } else {
        let mut out = vec![0.0; area(rows, cols, "output")?];
        matmul_rows(lhs, rhs, &mut out, rows, inner, cols)?;
        Ok(out)
    }
}

/// Pool token rows and L2-normalise with the landed embedding primitives.
pub fn pool_embedding(
    rows: &[f32],
    valid: &[bool],
    dim: usize,
    mode: PoolMode,
) -> Result<Vec<f32>, VkError> {
    let mut pooled = pool_rows(rows, valid.len(), dim, valid, mode)?;
    l2_normalize(&mut pooled)?;
    Ok(pooled)
}

/// Run the full admitted stack and return one L2-normalised embedding.
pub fn forward(
    x: &[f32],
    valid: &[bool],
    geometry: &EncoderGeometry,
    layers: &[EncoderLayerWeights<'_>],
    attention: &Attention,
    mode: PoolMode,
) -> Result<Vec<f32>, VkError> {
    geometry.admitted()?;
    if layers.len() != geometry.layers {
        return Err(invalid(format!(
            "encoder: layer count {} must be {}",
            layers.len(),
            geometry.layers
        )));
    }
    let mut hidden = x.to_vec();
    for weights in layers {
        hidden = forward_layer(&hidden, valid, geometry, weights, attention)?;
    }
    pool_embedding(&hidden, valid, geometry.width, mode)
}
