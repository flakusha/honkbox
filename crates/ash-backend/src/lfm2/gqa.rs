//! Reduced GQA decoder-block proof.
//!
//! One attention layer: Q/K/V projections, per-head Q/K RMS norm, per-token
//! RoPE, causal GQA with grouped KV heads, `wo` plus residual, then FFN RMS
//! norm and bias-free SwiGLU residual. Every primitive except dense matmul and
//! softmax comes from the landed `decoder_ops`. Both entry points take rows the
//! caller already operator-normed; `gqa_attention` is the bare operator for a
//! caller that owns the residual stream.

use super::{
    math::{matmul, softmax},
    spec::{RMS_EPS, ROPE_BASE},
};
use crate::{VkError, model::decoder_ops};

fn named(field: &str) -> VkError {
    VkError::Device(format!("lfm2 gqa: {field}"))
}

/// Row-major `[out, in]` weights; `wqkv` rows are Q | K | V.
#[derive(Debug, Clone)]
pub struct GqaWeights {
    pub width: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub ffn_width: usize,
    pub wqkv: Vec<f32>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub wo: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub ffn_gate: Vec<f32>,
    pub ffn_up: Vec<f32>,
    pub ffn_down: Vec<f32>,
}

impl GqaWeights {
    /// Deterministic synthetic fixture weights with reduced geometry.
    #[allow(clippy::too_many_arguments)] // synthetic fixture constructor
    pub fn synthetic(
        width: usize,
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        ffn_width: usize,
        seed: u64,
    ) -> Self {
        let mut seed = seed;
        let mut next = |len: usize| -> Vec<f32> {
            (0..len).map(|_| super::math::next_f32(&mut seed)).collect()
        };
        let q_width = q_heads * head_dim;
        let kv_width = kv_heads * head_dim;
        Self {
            width,
            q_heads,
            kv_heads,
            head_dim,
            ffn_width,
            wqkv: next((q_width + 2 * kv_width) * width),
            q_norm: next(head_dim),
            k_norm: next(head_dim),
            wo: next(width * q_width),
            ffn_norm: next(width),
            ffn_gate: next(ffn_width * width),
            ffn_up: next(ffn_width * width),
            ffn_down: next(width * ffn_width),
        }
    }
}

/// Caller-owned KV scratch for the single proof layer, `[time, head_dim]`.
/// L2 supplies the shared hybrid state runtime instead.
#[derive(Debug, Clone, PartialEq)]
pub struct KvScratch {
    kv_heads: usize,
    head_dim: usize,
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

impl KvScratch {
    pub fn new(kv_heads: usize, head_dim: usize) -> Self {
        Self {
            kv_heads,
            head_dim,
            keys: vec![Vec::new(); kv_heads],
            values: vec![Vec::new(); kv_heads],
        }
    }

    pub fn len(&self) -> usize {
        self.keys
            .first()
            .map_or(0, |lane| lane.len() / self.head_dim)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn clear(&mut self) {
        for lane in &mut self.keys {
            lane.clear();
        }
        for lane in &mut self.values {
            lane.clear();
        }
    }

    pub fn truncate(&mut self, len: usize) {
        let elements = len * self.head_dim;
        for lane in &mut self.keys {
            lane.truncate(elements);
        }
        for lane in &mut self.values {
            lane.truncate(elements);
        }
    }

    #[must_use]
    pub fn snapshot(&self) -> Self {
        self.clone()
    }

    pub fn restore(&mut self, snapshot: &Self) -> Result<(), VkError> {
        if snapshot.kv_heads != self.kv_heads || snapshot.head_dim != self.head_dim {
            return Err(named("snapshot geometry"));
        }
        self.keys.clone_from(&snapshot.keys);
        self.values.clone_from(&snapshot.values);
        Ok(())
    }
}

/// Causal grouped attention over already-normed rows `x`: appends this call's
/// K/V at `position`, then writes `wo(attended)` to `out` without a residual.
/// Every check completes before the cache is changed.
// One public operator entry point; head dimensions are small fixture sizes.
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
pub fn gqa_attention(
    x: &[f32],
    position: u64,
    weights: &GqaWeights,
    kv: &mut KvScratch,
    out: &mut [f32],
) -> Result<(), VkError> {
    let (width, qh, kh, hd, ffn) = (
        weights.width,
        weights.q_heads,
        weights.kv_heads,
        weights.head_dim,
        weights.ffn_width,
    );
    if width == 0 || qh == 0 || kh == 0 || hd == 0 || ffn == 0 || qh % kh != 0 {
        return Err(named("geometry"));
    }
    let qw = qh
        .checked_mul(hd)
        .ok_or_else(|| named("q width overflow"))?;
    let kw = kh
        .checked_mul(hd)
        .ok_or_else(|| named("kv width overflow"))?;
    let vw = kw;
    if x.is_empty() || !x.len().is_multiple_of(width) {
        return Err(named("token shape"));
    }
    let tokens = x.len() / width;
    if out.len() != x.len() {
        return Err(named("output length"));
    }
    if weights.wqkv.len() != (qw + kw + vw) * width
        || weights.q_norm.len() != hd
        || weights.k_norm.len() != hd
        || weights.wo.len() != width * qw
        || weights.ffn_norm.len() != width
        || weights.ffn_gate.len() != ffn * width
        || weights.ffn_up.len() != ffn * width
        || weights.ffn_down.len() != width * ffn
    {
        return Err(named("weight shape"));
    }
    if kv.kv_heads != kh || kv.head_dim != hd {
        return Err(named("kv geometry"));
    }
    let cached = u64::try_from(kv.len()).map_err(|_| named("cache length"))?;
    if cached != position {
        return Err(named("position/cache mismatch"));
    }

    let qkv = matmul(x, &weights.wqkv, tokens, width, qw + kw + vw)?;
    let mut q = vec![0.0_f32; tokens * qw];
    let mut key = vec![0.0_f32; tokens * kw];
    let mut value = vec![0.0_f32; tokens * kw];
    for token in 0..tokens {
        let from = token * (qw + kw + vw);
        q[token * qw..(token + 1) * qw].copy_from_slice(&qkv[from..from + qw]);
        key[token * kw..(token + 1) * kw].copy_from_slice(&qkv[from + qw..from + qw + kw]);
        value[token * kw..(token + 1) * kw]
            .copy_from_slice(&qkv[from + qw + kw..from + qw + kw + vw]);
    }

    let mut qn = vec![0.0_f32; q.len()];
    let mut kn = vec![0.0_f32; key.len()];
    decoder_ops::qk_norm(&q, &mut qn, tokens, qh, hd, &weights.q_norm, RMS_EPS)?;
    decoder_ops::qk_norm(&key, &mut kn, tokens, kh, hd, &weights.k_norm, RMS_EPS)?;
    let mut qr = vec![0.0_f32; qn.len()];
    let mut kr = vec![0.0_f32; kn.len()];
    for token in 0..tokens {
        let pos = position + token as u64;
        decoder_ops::rope(
            &qn[token * qw..(token + 1) * qw],
            &mut qr[token * qw..(token + 1) * qw],
            1,
            qh,
            hd,
            pos,
            hd,
            ROPE_BASE,
        )?;
        decoder_ops::rope(
            &kn[token * kw..(token + 1) * kw],
            &mut kr[token * kw..(token + 1) * kw],
            1,
            kh,
            hd,
            pos,
            hd,
            ROPE_BASE,
        )?;
    }

    let scale = 1.0 / (hd as f32).sqrt();
    let mut attended = vec![0.0_f32; tokens * qw];
    for token in 0..tokens {
        // Append before scoring: every visible step is causal by construction.
        for head in 0..kh {
            let from = token * kw + head * hd;
            kv.keys[head].extend_from_slice(&kr[from..from + hd]);
            kv.values[head].extend_from_slice(&value[from..from + hd]);
        }
        let len = kv.len();
        for head in 0..qh {
            let group = head * kh / qh;
            let q_base = token * qw + head * hd;
            let mut scores = Vec::with_capacity(len);
            for step in 0..len {
                let k_base = step * hd;
                let mut score = 0.0_f32;
                for d in 0..hd {
                    score += qr[q_base + d] * kv.keys[group][k_base + d];
                }
                scores.push(score * scale);
            }
            let probs = softmax(&scores)?;
            for d in 0..hd {
                let mut acc = 0.0_f32;
                for (step, &prob) in probs.iter().enumerate() {
                    acc += prob * kv.values[group][step * hd + d];
                }
                attended[q_base + d] = acc;
            }
        }
    }

    let projected = matmul(&attended, &weights.wo, tokens, qw, width)?;
    out.copy_from_slice(&projected);
    Ok(())
}

/// Append already-normed rows at `position`: `x + wo(attended)`, then the FFN
/// residual; earlier KV stays untouched.
pub fn gqa_block(
    x: &[f32],
    position: u64,
    weights: &GqaWeights,
    kv: &mut KvScratch,
    out: &mut [f32],
) -> Result<(), VkError> {
    gqa_attention(x, position, weights, kv, out)?;
    let (width, ffn) = (weights.width, weights.ffn_width);
    let tokens = x.len() / width;
    let mut residual = vec![0.0_f32; x.len()];
    for (dst, (&source, &delta)) in residual.iter_mut().zip(x.iter().zip(out.iter())) {
        *dst = source + delta;
    }
    let mut normed = vec![0.0_f32; x.len()];
    decoder_ops::rms_norm(
        &residual,
        &mut normed,
        tokens,
        width,
        &weights.ffn_norm,
        RMS_EPS,
    )?;
    let gate = matmul(&normed, &weights.ffn_gate, tokens, width, ffn)?;
    let up = matmul(&normed, &weights.ffn_up, tokens, width, ffn)?;
    let mut activated = vec![0.0_f32; gate.len()];
    decoder_ops::swiglu(&gate, &up, &mut activated)?;
    let down = matmul(&activated, &weights.ffn_down, tokens, ffn, width)?;
    for (dst, (&source, &delta)) in out.iter_mut().zip(residual.iter().zip(&down)) {
        *dst = source + delta;
    }
    Ok(())
}

#[cfg(test)]
#[path = "gqa/tests.rs"]
mod tests;
