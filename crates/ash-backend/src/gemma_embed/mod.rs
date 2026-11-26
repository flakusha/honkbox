//! Synthetic non-causal `gemma-embedding2` encoder proof (G1).
//!
//! Deliberately disconnected: no `lib.rs` module declaration, route, cache,
//! tokenizer or GGUF reader. Canonical geometry is strictly admitted; the
//! forward runs on caller-sized fixtures so an independent CPU reference can
//! inspect every block boundary without a device or real weights.
//!
//! ponytail: f32 host math stands in for the admitted BF16/F32 paths; quant
//! storage belongs to the real-weight proof in G2.

use crate::{
    VkError,
    embedding_pool::{PoolMode, l2_normalize, pool_rows},
    model::decoder_ops::{rms_norm, swiglu},
};

/// Canonical layer count from the model card.
pub const LAYERS: usize = 24;
/// Canonical hidden width.
pub const WIDTH: usize = 512;
/// Query heads per attention layer.
pub const Q_HEADS: usize = 4;
/// KV heads on a local layer.
pub const LOCAL_KV_HEADS: usize = 2;
/// KV heads on a global layer.
pub const GLOBAL_KV_HEADS: usize = 1;
/// Local attention window.
pub const WINDOW: usize = 1024;
/// Local layers between global layers.
pub const LOCAL_PER_GLOBAL: usize = 5;
/// Projection output width.
pub const PROJECTED_WIDTH: usize = 768;
/// MRL prefix widths, each independently normalized.
pub const MRL_DIMS: [usize; 4] = [128, 256, 512, 768];

fn invalid(message: impl Into<String>) -> VkError {
    VkError::Device(message.into())
}

fn area(a: usize, b: usize, field: &str) -> Result<usize, VkError> {
    a.checked_mul(b)
        .ok_or_else(|| invalid(format!("gemma_embed: {field} element count overflow")))
}

/// Activation dtype allowed by the model card; F16 is refused by name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    Bf16,
    F32,
    F16,
}

impl DType {
    pub fn name(self) -> &'static str {
        match self {
            Self::Bf16 => "BF16",
            Self::F32 => "F32",
            Self::F16 => "F16",
        }
    }
}

/// Geometry of one encoder. Reduced geometries are allowed by the forward;
/// [`Geometry::validate`] admits only the canonical embeddinggemma-2 shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Geometry {
    pub layers: usize,
    pub width: usize,
    pub q_heads: usize,
    pub local_kv_heads: usize,
    pub global_kv_heads: usize,
    pub local_per_global: usize,
    pub window: usize,
}

/// 24 layers, width 512, 4Q with 2 local/1 global KV, 5:1 plus final global.
pub const GEMMA_EMBEDDING2: Geometry = Geometry {
    layers: LAYERS,
    width: WIDTH,
    q_heads: Q_HEADS,
    local_kv_heads: LOCAL_KV_HEADS,
    global_kv_heads: GLOBAL_KV_HEADS,
    local_per_global: LOCAL_PER_GLOBAL,
    window: WINDOW,
};

impl Geometry {
    /// Per-head query/key width.
    pub fn head_dim(self) -> usize {
        self.width / self.q_heads
    }

    /// Whether a layer uses local (block-window) attention.
    pub fn is_local(self, layer: usize) -> Result<bool, VkError> {
        if layer >= self.layers {
            return Err(invalid(format!(
                "gemma_embed: layer {layer} exceeds layers {}",
                self.layers
            )));
        }
        let period = self
            .local_per_global
            .checked_add(1)
            .ok_or_else(|| invalid("gemma_embed: local_per_global overflow"))?;
        Ok(!(layer + 1).is_multiple_of(period))
    }

    /// KV heads for a layer (the GQA grouping factor is `q_heads / kv_heads`).
    pub fn kv_heads(self, layer: usize) -> Result<usize, VkError> {
        if self.is_local(layer)? {
            Ok(self.local_kv_heads)
        } else {
            Ok(self.global_kv_heads)
        }
    }

    /// Structural checks shared by canonical admission and reduced fixtures.
    pub fn check(self) -> Result<(), VkError> {
        if self.layers == 0 {
            return Err(invalid("gemma_embed: layers must be non-zero"));
        }
        if self.width == 0 {
            return Err(invalid("gemma_embed: width must be non-zero"));
        }
        if self.q_heads == 0 || self.local_kv_heads == 0 || self.global_kv_heads == 0 {
            return Err(invalid(
                "gemma_embed: q_heads, local_kv_heads and global_kv_heads must be non-zero",
            ));
        }
        if self.window == 0 {
            return Err(invalid("gemma_embed: window must be non-zero"));
        }
        if self.local_per_global == 0 {
            return Err(invalid("gemma_embed: local_per_global must be non-zero"));
        }
        if !self.width.is_multiple_of(self.q_heads) || self.head_dim() == 0 {
            return Err(invalid(
                "gemma_embed: width must be divisible by q_heads with non-zero head_dim",
            ));
        }
        if !self.q_heads.is_multiple_of(self.local_kv_heads) {
            return Err(invalid(
                "gemma_embed: q_heads must be divisible by local_kv_heads",
            ));
        }
        if !self.q_heads.is_multiple_of(self.global_kv_heads) {
            return Err(invalid(
                "gemma_embed: q_heads must be divisible by global_kv_heads",
            ));
        }
        let period = self
            .local_per_global
            .checked_add(1)
            .ok_or_else(|| invalid("gemma_embed: local_per_global overflow"))?;
        if !self.layers.is_multiple_of(period) || self.is_local(self.layers - 1)? {
            return Err(invalid(
                "gemma_embed: schedule must be 5:1 local/global with a final global layer",
            ));
        }
        Ok(())
    }

    /// Strict embeddinggemma-2 admission; every mismatch is named.
    pub fn validate(self) -> Result<(), VkError> {
        if self.layers != LAYERS {
            return Err(invalid(format!(
                "gemma_embed: layers must be {LAYERS}, got {}",
                self.layers
            )));
        }
        if self.width != WIDTH {
            return Err(invalid(format!(
                "gemma_embed: width must be {WIDTH}, got {}",
                self.width
            )));
        }
        if self.q_heads != Q_HEADS {
            return Err(invalid(format!(
                "gemma_embed: q_heads must be {Q_HEADS}, got {}",
                self.q_heads
            )));
        }
        if self.local_kv_heads != LOCAL_KV_HEADS {
            return Err(invalid(format!(
                "gemma_embed: local_kv_heads must be {LOCAL_KV_HEADS}, got {}",
                self.local_kv_heads
            )));
        }
        if self.global_kv_heads != GLOBAL_KV_HEADS {
            return Err(invalid(format!(
                "gemma_embed: global_kv_heads must be {GLOBAL_KV_HEADS}, got {}",
                self.global_kv_heads
            )));
        }
        if self.local_per_global != LOCAL_PER_GLOBAL {
            return Err(invalid(format!(
                "gemma_embed: local_per_global must be {LOCAL_PER_GLOBAL}, got {}",
                self.local_per_global
            )));
        }
        if self.window != WINDOW {
            return Err(invalid(format!(
                "gemma_embed: window must be {WINDOW}, got {}",
                self.window
            )));
        }
        self.check()
    }
}

/// Admit canonical geometry and activation dtype together.
pub fn validate_spec(geometry: Geometry, dtype: DType) -> Result<(), VkError> {
    check_dtype(dtype)?;
    geometry.validate()
}

/// F16 is explicitly outside the model card, whatever the geometry.
pub fn check_dtype(dtype: DType) -> Result<(), VkError> {
    match dtype {
        DType::Bf16 | DType::F32 => Ok(()),
        DType::F16 => Err(invalid(
            "gemma_embed: dtype F16 is not supported for gemma-embedding2; use BF16 or F32",
        )),
    }
}

/// Block-aligned non-causal window: a query sees every valid key in its own
/// window block, past or future; a global query sees the whole sequence.
pub fn attends(window: usize, global: bool, query: usize, key: usize) -> bool {
    global || (window != 0 && query / window == key / window)
}

/// Deterministic synthetic weights for one layer (data, not graph logic).
#[derive(Debug, Clone)]
pub struct LayerWeights {
    pub gain: Vec<f32>,
    pub wq: Vec<f32>,
    pub wk: Vec<f32>,
    pub wv: Vec<f32>,
    pub wo: Vec<f32>,
    pub ffn_gain: Vec<f32>,
    pub wg: Vec<f32>,
    pub wu: Vec<f32>,
    pub wd: Vec<f32>,
}

fn stream(layer: usize, tag: u8, len: usize) -> Vec<f32> {
    let mut state = 0x9E37_79B9_7F4A_7C15_u64
        .wrapping_mul((layer as u64).wrapping_add(1))
        .wrapping_add(u64::from(tag).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        #[allow(
            clippy::cast_precision_loss,
            reason = "shifted state is 24 bits, exactly representable in f32"
        )]
        let fraction = ((state >> 40) as f32) / 16_777_216.0;
        out.push((fraction - 0.5) * 0.125);
    }
    out
}

/// Generate one layer's synthetic projection matrices for a geometry.
pub fn synthetic_layer(layer: usize, geometry: Geometry) -> Result<LayerWeights, VkError> {
    geometry.check()?;
    if layer >= geometry.layers {
        return Err(invalid(format!(
            "gemma_embed: layer {layer} exceeds layers {}",
            geometry.layers
        )));
    }
    let width = geometry.width;
    let head_dim = geometry.head_dim();
    let q_dim = area(geometry.q_heads, head_dim, "q_dim")?;
    let kv_dim = area(geometry.kv_heads(layer)?, head_dim, "kv_dim")?;
    let square = area(width, width, "weights")?;
    Ok(LayerWeights {
        gain: stream(layer, 1, width),
        wq: stream(layer, 2, area(width, q_dim, "wq")?),
        wk: stream(layer, 3, area(width, kv_dim, "wk")?),
        wv: stream(layer, 4, area(width, kv_dim, "wv")?),
        wo: stream(layer, 5, area(q_dim, width, "wo")?),
        ffn_gain: stream(layer, 6, width),
        wg: stream(layer, 7, square),
        wu: stream(layer, 8, square),
        wd: stream(layer, 9, square),
    })
}

/// Synthetic width→768 head projection.
pub fn synthetic_projection(width: usize) -> Result<Vec<f32>, VkError> {
    let len = area(width, PROJECTED_WIDTH, "projection")?;
    Ok(stream(usize::MAX, 10, len))
}

fn matmul_rows(
    input: &[f32],
    weights: &[f32],
    rows: usize,
    cols: usize,
    out_cols: usize,
) -> Result<Vec<f32>, VkError> {
    let in_len = area(rows, cols, "matmul input")?;
    let weight_len = area(cols, out_cols, "matmul weights")?;
    if input.len() != in_len {
        return Err(invalid(format!(
            "gemma_embed: matmul input length {} must be {in_len}",
            input.len()
        )));
    }
    if weights.len() != weight_len {
        return Err(invalid(format!(
            "gemma_embed: matmul weights length {} must be {weight_len}",
            weights.len()
        )));
    }
    let mut out = vec![0.0; area(rows, out_cols, "matmul output")?];
    for row in 0..rows {
        for column in 0..out_cols {
            let mut sum = 0.0_f32;
            for depth in 0..cols {
                sum += input[row * cols + depth] * weights[depth * out_cols + column];
            }
            out[row * out_cols + column] = sum;
        }
    }
    Ok(out)
}

fn attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    geometry: Geometry,
    layer: usize,
    valid: &[bool],
) -> Result<Vec<f32>, VkError> {
    let head_dim = geometry.head_dim();
    let kv_heads = geometry.kv_heads(layer)?;
    let group = geometry.q_heads / kv_heads;
    let global = !geometry.is_local(layer)?;
    let q_stride = area(geometry.q_heads, head_dim, "q_stride")?;
    let kv_stride = area(kv_heads, head_dim, "kv_stride")?;
    let tokens = valid.len();
    let mut out = vec![0.0; area(tokens, q_stride, "attention output")?];
    #[allow(
        clippy::cast_precision_loss,
        reason = "head dimension is a small exact count"
    )]
    let scale = (head_dim as f32).sqrt().recip();

    for query in 0..tokens {
        let keys: Vec<usize> = (0..tokens)
            .filter(|&key| valid[key] && attends(geometry.window, global, query, key))
            .collect();
        if keys.is_empty() {
            continue;
        }
        for head in 0..geometry.q_heads {
            let kv = head / group;
            let q_base = query * q_stride + head * head_dim;
            let mut scores = Vec::with_capacity(keys.len());
            let mut maximum = f32::NEG_INFINITY;
            for &key in &keys {
                let k_base = key * kv_stride + kv * head_dim;
                let score: f32 = (0..head_dim)
                    .map(|dim| q[q_base + dim] * k[k_base + dim])
                    .sum::<f32>()
                    * scale;
                scores.push(score);
                if score > maximum {
                    maximum = score;
                }
            }
            let mut total = 0.0_f32;
            for score in &mut scores {
                *score = (*score - maximum).exp();
                total += *score;
            }
            for dim in 0..head_dim {
                let mut weighted = 0.0_f32;
                for (&key, &probability) in keys.iter().zip(&scores) {
                    weighted += probability * v[key * kv_stride + kv * head_dim + dim];
                }
                out[q_base + dim] = weighted / total;
            }
        }
    }
    Ok(out)
}

/// Run all layers with padding-aware attention; the last state is final.
pub fn encode(
    input: &[f32],
    valid: &[bool],
    geometry: Geometry,
    dtype: DType,
) -> Result<Vec<Vec<f32>>, VkError> {
    check_dtype(dtype)?;
    geometry.check()?;
    let tokens = valid.len();
    if tokens == 0 {
        return Err(invalid("gemma_embed: tokens must be non-zero"));
    }
    let expected = area(tokens, geometry.width, "tokens*width")?;
    if input.len() != expected {
        return Err(invalid(format!(
            "gemma_embed: input length {} must be tokens*width {expected}",
            input.len()
        )));
    }
    if !input.iter().all(|value| value.is_finite()) {
        return Err(invalid("gemma_embed: input must be finite"));
    }

    let mut hidden = input.to_vec();
    let mut history = Vec::with_capacity(geometry.layers);
    for layer in 0..geometry.layers {
        let weights = synthetic_layer(layer, geometry)?;
        let mut normalized = vec![0.0; expected];
        rms_norm(
            &hidden,
            &mut normalized,
            tokens,
            geometry.width,
            &weights.gain,
            1e-5,
        )?;

        let query = matmul_rows(
            &normalized,
            &weights.wq,
            tokens,
            geometry.width,
            geometry.width,
        )?;
        let kv_dim = geometry.kv_heads(layer)? * geometry.head_dim();
        let key = matmul_rows(&normalized, &weights.wk, tokens, geometry.width, kv_dim)?;
        let value = matmul_rows(&normalized, &weights.wv, tokens, geometry.width, kv_dim)?;
        let attended = attention(&query, &key, &value, geometry, layer, valid)?;
        let projected = matmul_rows(
            &attended,
            &weights.wo,
            tokens,
            geometry.width,
            geometry.width,
        )?;
        for (value, delta) in hidden.iter_mut().zip(projected) {
            *value += delta;
        }

        let mut normalized_ffn = vec![0.0; expected];
        rms_norm(
            &hidden,
            &mut normalized_ffn,
            tokens,
            geometry.width,
            &weights.ffn_gain,
            1e-5,
        )?;
        let gate = matmul_rows(
            &normalized_ffn,
            &weights.wg,
            tokens,
            geometry.width,
            geometry.width,
        )?;
        let up = matmul_rows(
            &normalized_ffn,
            &weights.wu,
            tokens,
            geometry.width,
            geometry.width,
        )?;
        let mut gated = vec![0.0; expected];
        swiglu(&gate, &up, &mut gated)?;
        let ffn = matmul_rows(&gated, &weights.wd, tokens, geometry.width, geometry.width)?;
        for (value, delta) in hidden.iter_mut().zip(ffn) {
            *value += delta;
        }
        history.push(hidden.clone());
    }
    Ok(history)
}

/// Native 768 vector plus all four re-normalized MRL prefixes.
#[derive(Debug, Clone)]
pub struct MrlEmbedding {
    pub dims: [usize; 4],
    pub prefixes: [Vec<f32>; 4],
}

impl MrlEmbedding {
    pub fn native(&self) -> &[f32] {
        &self.prefixes[3]
    }
}

fn normalized_prefix(native: &[f32], dim: usize) -> Result<Vec<f32>, VkError> {
    if dim > native.len() {
        return Err(invalid(format!(
            "gemma_embed: MRL dim {dim} exceeds native width {}",
            native.len()
        )));
    }
    let mut prefix = native[..dim].to_vec();
    l2_normalize(&mut prefix)?;
    Ok(prefix)
}

/// Mean-pool valid final states, project 512→768, normalize, then emit MRL.
pub fn embed_head(
    final_states: &[f32],
    valid: &[bool],
    projection: &[f32],
    geometry: Geometry,
) -> Result<MrlEmbedding, VkError> {
    geometry.check()?;
    let tokens = valid.len();
    if tokens == 0 {
        return Err(invalid("gemma_embed: tokens must be non-zero"));
    }
    let expected = area(tokens, geometry.width, "tokens*width")?;
    if final_states.len() != expected {
        return Err(invalid(format!(
            "gemma_embed: final states length {} must be tokens*width {expected}",
            final_states.len()
        )));
    }
    let pooled = pool_rows(final_states, tokens, geometry.width, valid, PoolMode::Mean)?;
    let mut native = matmul_rows(&pooled, projection, 1, geometry.width, PROJECTED_WIDTH)?;
    l2_normalize(&mut native)?;
    Ok(MrlEmbedding {
        dims: MRL_DIMS,
        prefixes: [
            normalized_prefix(&native, MRL_DIMS[0])?,
            normalized_prefix(&native, MRL_DIMS[1])?,
            normalized_prefix(&native, MRL_DIMS[2])?,
            normalized_prefix(&native, MRL_DIMS[3])?,
        ],
    })
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
